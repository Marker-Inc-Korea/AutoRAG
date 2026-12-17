from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

TESTED_AUTORAG_VERSION = "2.17.2"

SERIES_ROOT = Path(__file__).resolve().parent
DATA_DIR = SERIES_ROOT / "data"
HANDOVER_DIR = DATA_DIR / "handover"
_CLI_BIN_DIR = SERIES_ROOT / ".autorag-cli" / "node_modules" / ".bin"
MINSYNC_CACHE_DIR = SERIES_ROOT / ".autorag-cli" / "minsync-bin"
DEVICE_NOTE = SERIES_ROOT / ".autorag-cli" / "minsync-device.json"
LOCAL_CLI = _CLI_BIN_DIR / ("autorag.cmd" if os.name == "nt" else "autorag")
REAL_CONFIG = Path.home() / ".autorag" / "config.json"

_NOISE = ("ExperimentalWarning", "trace-warnings")


class AutoRAGError(RuntimeError):
    pass


def _semver_key(path: Path) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", path.as_posix()))


def _find_node_dir() -> Path | None:
    home = Path.home()
    glob_candidates = [
        *sorted(home.glob(".nvm/versions/node/*/bin"), key=_semver_key, reverse=True),
        *sorted(home.glob(".fnm/node-versions/*/installation/bin"), key=_semver_key, reverse=True),
        *sorted(home.glob("Library/Application Support/fnm/node-versions/*/installation/bin"), key=_semver_key, reverse=True),
        *sorted(home.glob(".local/share/mise/installs/node/*/bin"), key=_semver_key, reverse=True),
    ]
    fixed_candidates = [
        home / ".volta" / "bin",
        home / ".asdf" / "shims",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]
    binary = "node.exe" if os.name == "nt" else "node"
    for folder in (*glob_candidates, *fixed_candidates):
        if (folder / binary).is_file():
            return folder
    return None


def _process_cwd(pid: str) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        pass
    found = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
    return next((line[1:] for line in found.splitlines() if line.startswith("n")), "")


def _with_minsync_cache(path: str) -> str:
    name = "minsync.exe" if os.name == "nt" else "minsync"
    if (MINSYNC_CACHE_DIR / name).exists():
        return os.pathsep.join([str(MINSYNC_CACHE_DIR), path])
    return path


def _runtime_path(base_path: str | None = None) -> str:
    current = base_path if base_path is not None else os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    extras: list[Path] = []
    if not shutil.which("node", path=current):
        node_dir = _find_node_dir()
        if node_dir:
            extras.append(node_dir)
    for folder in (Path.home() / ".local" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
        if folder.is_dir():
            extras.append(folder)
    for folder in extras:
        entry = str(folder)
        if entry not in parts:
            parts.append(entry)
    return os.pathsep.join(parts)


def find_autorag() -> str:
    candidates = [
        os.environ.get("AUTORAG_BIN"),
        str(LOCAL_CLI) if LOCAL_CLI.exists() else None,
        shutil.which("autorag", path=_runtime_path()),
    ]
    for candidate in candidates:
        if candidate:
            return candidate
    raise AutoRAGError(
        "Could not find the autorag CLI.\n"
        "Install it next to these notebooks:  uv run python tools/install_autorag.py\n"
        "or set AUTORAG_BIN to the path of an existing autorag binary."
    )


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else "(missing)"


@dataclass
class RunResult:
    data: dict
    seconds: float
    stderr: str


class Sandbox:

    def __init__(self, autorag_bin: str | None = None, prefix: str = "autorag-lab-") -> None:
        self.bin = autorag_bin or find_autorag()
        self._closed = False
        self.real_fingerprint_before = fingerprint(REAL_CONFIG)
        self.root = Path(tempfile.mkdtemp(prefix=prefix))
        self.docs = self.root / "docs"
        self.workspace = self.root / "workspace"
        self.home = self.root / ".autorag-home"
        for folder in (self.docs, self.workspace, self.home):
            folder.mkdir(parents=True)
        self._servers: list[ModelServer] = []
        self.config_path = self.home / "config.json"
        self.env = {
            **os.environ,
            "PATH": _with_minsync_cache(_runtime_path()),
            "AUTORAG_HOME": str(self.home),
            "AUTORAG_CONFIG": str(self.config_path),
            "PI_CODING_AGENT_DIR": str(self.root / ".pi-agent"),
        }
        if not self.env["AUTORAG_CONFIG"].startswith(str(self.root)):
            raise AutoRAGError("The config path points outside the sandbox. Stopping.")
        atexit.register(self._cleanup_temp)


    def run(self, *args: str) -> RunResult:
        started = time.time()
        proc = subprocess.run([self.bin, *args], cwd=self.workspace, env=self.env, capture_output=True, text=True)
        seconds = round(time.time() - started, 1)
        stderr = "\n".join(line for line in proc.stderr.splitlines() if not any(n in line for n in _NOISE))
        if proc.returncode != 0:
            raise AutoRAGError(f"autorag {' '.join(args)} failed (exit {proc.returncode})\n{stderr or proc.stdout}")
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            data = {"output": proc.stdout.strip()}
        return RunResult(data, seconds, stderr)

    def _remember_cpu(self) -> None:
        embedder = self.minsync_setting("embedder", "id")
        if embedder:
            DEVICE_NOTE.parent.mkdir(parents=True, exist_ok=True)
            DEVICE_NOTE.write_text(json.dumps({"device": "cpu", "embedder": embedder}), encoding="utf-8")

    def _start_on_cpu(self) -> bool:
        config_toml = self.minsync_dir / ".minsync" / "config.toml"
        name = "minsync.exe" if os.name == "nt" else "minsync"
        binary = MINSYNC_CACHE_DIR / name
        if config_toml.exists() or not DEVICE_NOTE.exists() or not binary.exists():
            return False
        note = json.loads(DEVICE_NOTE.read_text(encoding="utf-8"))
        self.minsync_dir.mkdir(parents=True, exist_ok=True)
        init = subprocess.run(
            [str(binary), "init", "--format", "json", "--embedder", note["embedder"]],
            cwd=self.minsync_dir, env=self.env, capture_output=True, text=True,
        )
        if init.returncode != 0 or not config_toml.exists():
            shutil.rmtree(self.minsync_dir / ".minsync", ignore_errors=True)
            return False
        use_cpu_device(self.workspace)
        return True

    def _cache_minsync(self) -> None:
        name = "minsync.exe" if os.name == "nt" else "minsync"
        installed = self.workspace / ".autorag" / "bin" / name
        cached = MINSYNC_CACHE_DIR / name
        if installed.exists() and not cached.exists():
            MINSYNC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            partial = cached.with_suffix(".partial")
            shutil.copy2(installed, partial)
            os.replace(partial, cached)

    def version(self) -> str:
        return self.run("--version").data.get("output", "")


    def add_documents(self, source: dict[str, str] | Path | str) -> list[str]:
        if isinstance(source, dict):
            for name, text in source.items():
                target = self.docs / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
        elif Path(source).is_file():
            shutil.copy2(Path(source), self.docs / Path(source).name)
        else:
            shutil.copytree(Path(source), self.docs, dirs_exist_ok=True)
        return sorted(str(p.relative_to(self.docs)) for p in self.docs.rglob("*") if p.is_file())

    def init_lite(self) -> RunResult:
        return self.run("lite", "init", "--search-paths", str(self.docs), "--workspace", str(self.workspace))

    def config(self) -> dict:
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def write_config(self, config: dict) -> None:
        self.config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    def refresh(self, cpu_fallback: bool = True, quiet: bool = False) -> dict:
        if cpu_fallback and self._start_on_cpu() and not quiet:
            print("This computer failed the ANE self-test before -> indexing on the CPU from the start")
        result = self.run("refresh", "--json")
        self._cache_minsync()
        self._print_refresh(result, quiet)
        if not result.data.get("ok") and cpu_fallback and _ane_failed(result.data):
            if not quiet:
                print("ANE self-test failed -> switching MinSync to the CPU and indexing again")
            use_cpu_device(self.workspace)
            result = self.run("refresh", "--json")
            self._print_refresh(result, quiet)
            if result.data.get("ok"):
                self._remember_cpu()
        if not result.data.get("ok"):
            errors = [d["message"] for d in result.data.get("diagnostics", []) if d.get("severity") == "error"]
            raise AutoRAGError("Indexing failed:\n" + "\n".join(errors or [json.dumps(result.data)[:500]]))
        return result.data

    @staticmethod
    def _print_refresh(result: RunResult, quiet: bool) -> None:
        if quiet:
            return
        synced = (result.data.get("minsync") or {}).get("synced")
        print(f"refresh: ok={result.data.get('ok')}, indexed files={synced}, {result.seconds}s")
        for diag in result.data.get("diagnostics", []):
            if diag.get("severity") == "error":
                print(f"  [error] {diag['code']}: {diag['message'][:200]}")

    def status(self) -> dict:
        return self.run("status", "--json").data


    def parsed_path(self, name: str) -> Path:
        virtual_path = f"/{self.docs.name}/{name}"
        digest = hashlib.sha256(virtual_path.encode("utf-8")).hexdigest()
        return self.workspace / ".autorag" / "parsed" / "files" / f"{digest}.md"

    def parsed_text(self, name: str) -> str | None:
        path = self.parsed_path(name)
        return path.read_text(encoding="utf-8") if path.exists() else None

    def kordoc(self, name: str, *args: str) -> subprocess.CompletedProcess:
        folder = Path(self.bin).parent
        binary = folder / ("kordoc.cmd" if os.name == "nt" else "kordoc")
        if not binary.exists():
            raise AutoRAGError(f"kordoc was not found next to the autorag CLI ({folder}).")
        proc = subprocess.run([str(binary), str(self.docs / name), *args], env=self.env, capture_output=True, text=True)
        proc.stderr = "\n".join(line for line in proc.stderr.splitlines() if not any(n in line for n in _NOISE))
        return proc


    def retrieve(self, question: str, top_k: int = 3) -> dict:
        result = self.run("lite", "retrieve", question, "--top-k", str(top_k), "--json")
        result.data["seconds"] = result.seconds
        return result.data

    def ranking(self, question: str, top_k: int = 3) -> list[str]:
        names: list[str] = []
        for hit in self.retrieve(question, top_k)["results"]:
            name = Path(hit["source"]).name
            if name not in names:
                names.append(name)
        return names

    def search(self, question: str, debug: bool = True, timeout: int = 900) -> dict:
        args = [self.bin, "search", question, "--json"] + (["--debug"] if debug else [])
        started = time.time()
        proc = subprocess.run(args, cwd=self.workspace, env=self.env, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            stderr = "\n".join(line for line in proc.stderr.splitlines() if not any(n in line for n in _NOISE))
            raise AutoRAGError(f"autorag search failed (exit {proc.returncode})\n{stderr or proc.stdout}")
        parsed = parse_search_stream(proc.stdout)
        parsed["seconds"] = round(time.time() - started, 1)
        return parsed


    @property
    def minsync_dir(self) -> Path:
        return self.workspace / ".autorag" / "minsync"

    def minsync_bin(self) -> str:
        local = self.workspace / ".autorag" / "bin" / ("minsync.exe" if os.name == "nt" else "minsync")
        if local.exists():
            return str(local)
        found = shutil.which("minsync", path=self.env["PATH"])
        if not found:
            raise AutoRAGError("minsync was not found. Run sandbox.refresh() first.")
        return found

    def minsync_query(self, text: str, mode: str = "hybrid", k: int = 10) -> list[dict]:
        proc = subprocess.run(
            [self.minsync_bin(), "query", "--format", "json", "--mode", mode, "-k", str(k), text],
            cwd=self.minsync_dir, env=self.env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise AutoRAGError(f"minsync query failed (exit {proc.returncode})\n{proc.stderr.strip()}")
        hits = json.loads(proc.stdout)
        for hit in hits:
            hit["file"] = Path(hit["path"]).name[: -len(".md")]
        return hits

    def minsync_setting(self, section: str, key: str) -> str | None:
        current = None
        toml_path = self.minsync_dir / ".minsync" / "config.toml"
        for line in toml_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                current = stripped[1:-1]
            elif current == section and re.match(rf"^{re.escape(key)}\s*=", stripped):
                value = stripped.split("=", 1)[1].strip()
                return json.loads(value) if value.startswith('"') else value
        return None

    def serve_model(self, sparse: bool = False) -> ModelServer:
        server = ModelServer(self, sparse)
        self._servers.append(server)
        return server


    def _stop_servers(self) -> None:
        for server in getattr(self, "_servers", []):
            server.close()
        self._stop_background_serves()

    def _stop_background_serves(self) -> None:
        if os.name == "nt" or not hasattr(self, "root"):
            return
        listing = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True, text=True).stdout
        prefixes = (str(self.root), str(self.root.resolve()))
        for line in listing.splitlines():
            pid, _, command = line.strip().partition(" ")
            if " serve" not in command or "minsync" not in command:
                continue
            if command.startswith(prefixes) or _process_cwd(pid).startswith(prefixes):
                try:
                    os.kill(int(pid), 15)
                except (ProcessLookupError, ValueError):
                    pass

    def _cleanup_temp(self) -> None:
        self._stop_servers()
        if not self._closed and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_servers()
        shutil.rmtree(self.root, ignore_errors=True)
        after = fingerprint(REAL_CONFIG)
        if after != self.real_fingerprint_before:
            raise AutoRAGError(f"~/.autorag/config.json changed: {self.real_fingerprint_before} -> {after}")
        print(f"Sandbox removed. Real config fingerprint unchanged: {after}")

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Sandbox(root={self.root})"


class ModelServer:

    def __init__(self, sandbox: Sandbox, sparse: bool, timeout: float = 300) -> None:
        self.kind = "sparse" if sparse else "dense"
        state_dir = sandbox.root / f"serve-{self.kind}"
        state_dir.mkdir(exist_ok=True)
        self._log = state_dir / "serve.log"
        args = [sandbox.minsync_bin(), "serve", "--format", "json", "--state-dir", str(state_dir), "--idle-timeout", "1800"]
        if sparse:
            args.append("--sparse")
        with self._log.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(args, cwd=sandbox.minsync_dir, env=sandbox.env, stdout=log, stderr=subprocess.STDOUT)
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.url = self._wait_for_url(state_dir, timeout)
        self.info = json.loads(self._http.open(f"{self.url}/health", timeout=30).read())
        self.model_id = self.info["model_id"]

    def _wait_for_url(self, state_dir: Path, timeout: float) -> str:
        deadline = time.time() + timeout
        while time.time() < deadline:
            for line in self._log.read_text(encoding="utf-8").splitlines():
                if line.startswith("{") and '"url"' in line:
                    return json.loads(line)["url"]
            port_file = state_dir / "port"
            if port_file.exists() and port_file.read_text().strip():
                return f"http://127.0.0.1:{port_file.read_text().strip()}"
            if self.process.poll() is not None:
                break
            time.sleep(0.5)
        self.close()
        raise AutoRAGError(f"minsync serve did not start:\n{self._log.read_text(encoding='utf-8')[-2000:]}")

    def post(self, path: str, body: dict) -> object:
        request = urllib.request.Request(
            f"{self.url}{path}", json.dumps(body).encode("utf-8"), {"content-type": "application/json"}
        )
        return json.loads(self._http.open(request, timeout=300).read())

    def encode_sparse(self, texts: list[str]) -> list[dict[int, float]]:
        rows = self.post("/embed_sparse", {"inputs": texts})
        return [{entry["index"]: entry["value"] for entry in row} for row in rows]

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = self.post("/v1/embeddings", {"model": self.model_id, "input": texts})["data"]
        return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __repr__(self) -> str:
        return f"ModelServer({self.kind}, {self.model_id}, {self.url})"


def model_cache_dirs() -> list[Path]:
    candidates = []
    if os.environ.get("INL_CACHE_DIR"):
        root = Path(os.environ["INL_CACHE_DIR"])
        candidates += [root, root / "models"]
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "im-not-llm" / "models")
    candidates.append(Path.home() / ".cache" / "im-not-llm" / "models")
    return [folder for folder in candidates if folder.is_dir()]


def splade_vocabulary(model_id: str = "nlpai-lab/KURE-Sparse-nano") -> dict[int, str] | None:
    folder_name = "models--" + model_id.replace("/", "--")
    for cache in model_cache_dirs():
        for snapshot in sorted((cache / folder_name / "snapshots").glob("*")):
            tokenizer_file = snapshot / "tokenizer.json"
            pooling = sorted(snapshot.glob("*SpladePooling/config.json"))
            if not tokenizer_file.exists() or not pooling:
                continue
            vocab = json.loads(tokenizer_file.read_text(encoding="utf-8"))["model"]["vocab"]
            canonical = json.loads(pooling[0].read_text(encoding="utf-8"))["canonical_ids"]
            names: dict[int, str] = {}
            for token, token_id in vocab.items():
                if token_id >= len(canonical):
                    continue
                position = canonical[token_id]
                if position not in names or (names[position].startswith("##") and not token.startswith("##")):
                    names[position] = token
            return names
    return None


def _ane_failed(data: dict) -> bool:
    return "ANE self-test failed" in json.dumps(data, ensure_ascii=False)


def use_cpu_device(workspace: Path) -> None:
    for toml_path in sorted((workspace / ".autorag").rglob(".minsync/config.toml")):
        _set_cpu_device(toml_path)


def _set_cpu_device(toml_path: Path) -> None:
    lines = toml_path.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    in_target = False
    has_device = False

    def flush() -> None:
        nonlocal has_device
        if in_target and not has_device:
            trailing: list[str] = []
            while out and out[-1].strip() == "":
                trailing.append(out.pop())
            out.append('device = "cpu"\n')
            out.extend(reversed(trailing))
        has_device = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            flush()
            in_target = stripped in ("[embedder]", "[sparse]")
            out.append(line)
            continue
        if in_target and re.match(r"^device\s*=", stripped):
            out.append('device = "cpu"\n')
            has_device = True
            continue
        out.append(line)
    flush()
    toml_path.write_text("".join(out), encoding="utf-8")


def show_results(data: dict, width: int = 90) -> None:
    seconds = data.get("seconds")
    print(f"Q: {data['query']}" + (f"  ({seconds}s)" if seconds is not None else ""))
    for hit in data["results"]:
        meta = hit["metadata"]
        body = hit["content"]
        if body.startswith("files/"):
            body = body.split("\n", 1)[-1]
        body = " ".join(body.split())
        print(
            f"  [{hit['number']}] {Path(hit['source']).name:<20} score={hit['score']:.2f}  "
            f"section={meta.get('section')!r} lines {meta.get('lineNumber')}-{meta.get('lineEnd')}"
        )
        print(f"       {body[:width]}")
    if data.get("unsearched"):
        print("  not searched:", data["unsearched"])


def load_eval_set(name: str = "basic") -> list[dict]:
    return json.loads((DATA_DIR / "eval" / f"{name}.json").read_text(encoding="utf-8"))


LOCAL_ENV_FILE = SERIES_ROOT / ".env.local"
DEFAULT_CHAT_MODEL = "gpt-6-luna"
QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_CHAT_MODEL = "qwen3.8-flash"


def load_local_env(path: Path = LOCAL_ENV_FILE) -> list[str]:
    loaded = []
    if not path.exists():
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().partition("=")
        if not sep or name.startswith("#") or not name:
            continue
        if not os.environ.get(name):
            os.environ[name] = value.strip().strip('"').strip("'")
            loaded.append(name)
    return loaded


def _qwen_settings() -> dict:
    base_url = os.environ.get("DASHSCOPE_BASE_URL") or QWEN_BASE_URL
    wire_model = os.environ.get("QWEN_MODEL") or QWEN_CHAT_MODEL
    chat_model = {
        "provider": "dashscope",
        "id": wire_model,
        "api": "openai-completions",
        "baseUrl": base_url,
        "apiKeyEnv": "DASHSCOPE_API_KEY",
    }
    return {
        "provider": "dashscope",
        "base_url": base_url,
        "key_env": "DASHSCOPE_API_KEY",
        "model": wire_model,
        "autorag": {
            "model": chat_model,
            "jev": {"backend": "sllm", "sllm": {"model": chat_model}},
            "queryDecomposition": {"model": chat_model},
        },
    }


def llm_settings(model: str = DEFAULT_CHAT_MODEL) -> dict | None:
    if os.environ.get("DASHSCOPE_API_KEY"):
        return _qwen_settings()
    if os.environ.get("OPENAI_API_KEY"):
        provider, base_url, key_env, wire_model = "openai", "https://api.openai.com/v1", "OPENAI_API_KEY", model
    elif os.environ.get("OPENROUTER_API_KEY"):
        provider, base_url, key_env = "openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
        wire_model = model if "/" in model else f"openai/{model}"
    else:
        return None
    chat_model = {"provider": provider, "id": wire_model}
    return {
        "provider": provider,
        "base_url": base_url,
        "key_env": key_env,
        "model": wire_model,
        "autorag": {"model": chat_model, "jev": {"backend": provider}, "queryDecomposition": {"model": chat_model}},
    }


def parse_search_stream(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    parsed: dict = {"progress": [], "preliminary": None, "revisions": [], "final": None}
    position = 0
    while True:
        while position < len(stdout) and stdout[position].isspace():
            position += 1
        if position >= len(stdout):
            break
        value, position = decoder.raw_decode(stdout, position)
        kind = value.get("type") if isinstance(value, dict) else None
        if kind == "progress":
            parsed["progress"].append(value["text"])
        elif kind == "preliminary":
            parsed["preliminary"] = value.get("response", value)
        elif kind == "revision":
            parsed["revisions"].append(value)
        else:
            parsed["final"] = value
    return parsed
