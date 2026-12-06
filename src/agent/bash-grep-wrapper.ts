import { chmodSync, existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { pathEnvValue } from "../process/path-env.ts";

export const DEFAULT_BASH_GREP_TIMEOUT_SEC = 5;
export const BASH_GREP_TIMEOUT_ENV = "AUTORAG_BASH_GREP_TIMEOUT_SEC";
export const BASH_GREP_TIMEOUT_EXIT_CODE = 124;

export interface BashGrepWrapperOptions {
	readonly platform?: NodeJS.Platform;
	readonly timeoutSec?: number;
	readonly realGrepPath?: string;
	readonly pathEnv?: string;
}

export interface BashGrepWrapper {
	readonly binDir: string | undefined;
	readonly realGrepPath: string | undefined;
	prependToPath(env?: NodeJS.ProcessEnv): NodeJS.ProcessEnv;
	dispose(): void;
}

function shellSingleQuote(value: string): string {
	return `'${value.replaceAll("'", "'\\''")}'`;
}

function resolveRealGrep(pathEnv: string | undefined, skipDir?: string): string | undefined {
	const dirs = (pathEnv ?? "").split(delimiter).filter(Boolean);
	for (const dir of dirs) {
		if (skipDir !== undefined && dir === skipDir) continue;
		const candidate = join(dir, "grep");
		if (existsSync(candidate)) return candidate;
	}
	for (const fallback of ["/usr/bin/grep", "/bin/grep"]) {
		if (existsSync(fallback)) return fallback;
	}
	return undefined;
}

function buildGrepShimScript(realGrepPath: string, defaultTimeoutSec: number): string {
	return `#!/bin/sh
REAL_GREP=${shellSingleQuote(realGrepPath)}
TIMEOUT_SEC="\${${BASH_GREP_TIMEOUT_ENV}:-${defaultTimeoutSec}}"

IS_RECURSIVE=0
HAS_BINARY_OPT=0
HAS_EXPLICIT_PATTERN=0
POSITIONAL=0
HAS_FILE_ARG=0
EXPECT_ARG=""
END_OPTS=0

for arg in "$@"; do
  if [ "$END_OPTS" -eq 1 ]; then
    POSITIONAL=$((POSITIONAL + 1))
    if [ "$HAS_EXPLICIT_PATTERN" -eq 1 ] || [ "$POSITIONAL" -ge 2 ]; then
      if [ "$arg" != "-" ]; then
        HAS_FILE_ARG=1
      fi
    fi
    continue
  fi
  if [ -n "$EXPECT_ARG" ]; then
    if [ "$EXPECT_ARG" = "d" ] && [ "$arg" = "recurse" ]; then
      IS_RECURSIVE=1
    fi
    EXPECT_ARG=""
    continue
  fi
  case "$arg" in
    --)
      END_OPTS=1
      ;;
    --recursive|--dereference-recursive|--directories=recurse)
      IS_RECURSIVE=1
      ;;
    --binary-files=*|--text)
      HAS_BINARY_OPT=1
      ;;
    --binary-files)
      HAS_BINARY_OPT=1
      EXPECT_ARG="val"
      ;;
    --regexp=*|--file=*)
      HAS_EXPLICIT_PATTERN=1
      ;;
    --regexp|--file)
      HAS_EXPLICIT_PATTERN=1
      EXPECT_ARG="val"
      ;;
    --directories)
      EXPECT_ARG="d"
      ;;
    --max-count|--after-context|--before-context|--context|--devices|--label|--include|--exclude|--exclude-from|--exclude-dir|--color|--colour)
      EXPECT_ARG="val"
      ;;
    --*)
      ;;
    -)
      POSITIONAL=$((POSITIONAL + 1))
      ;;
    -*)
      rest="\${arg#-}"
      while [ -n "$rest" ]; do
        ch="\${rest%"\${rest#?}"}"
        rest="\${rest#?}"
        case "$ch" in
          r|R) IS_RECURSIVE=1 ;;
          a|I) HAS_BINARY_OPT=1 ;;
          e|f)
            HAS_EXPLICIT_PATTERN=1
            if [ -z "$rest" ]; then EXPECT_ARG="val"; fi
            break
            ;;
          d)
            if [ -z "$rest" ]; then
              EXPECT_ARG="d"
            elif [ "$rest" = "recurse" ]; then
              IS_RECURSIVE=1
            fi
            break
            ;;
          m|A|B|C|D)
            if [ -z "$rest" ]; then EXPECT_ARG="val"; fi
            break
            ;;
        esac
      done
      ;;
    *)
      POSITIONAL=$((POSITIONAL + 1))
      if [ "$HAS_EXPLICIT_PATTERN" -eq 1 ] || [ "$POSITIONAL" -ge 2 ]; then
        HAS_FILE_ARG=1
      fi
      ;;
  esac
done

SHOULD_TIMEOUT=0
if [ "$TIMEOUT_SEC" != "0" ] && [ -n "$TIMEOUT_SEC" ]; then
  if [ "$IS_RECURSIVE" -eq 1 ] || [ "$HAS_FILE_ARG" -eq 1 ]; then
    SHOULD_TIMEOUT=1
  fi
fi

if [ "$SHOULD_TIMEOUT" -eq 0 ]; then
  if [ "$IS_RECURSIVE" -eq 1 ] && [ "$HAS_BINARY_OPT" -eq 0 ]; then
    exec "$REAL_GREP" -I "$@"
  fi
  exec "$REAL_GREP" "$@"
fi

if [ "$IS_RECURSIVE" -eq 1 ] && [ "$HAS_BINARY_OPT" -eq 0 ]; then
  "$REAL_GREP" -I "$@" &
else
  "$REAL_GREP" "$@" &
fi
GREP_PID=$!

(
  trap 'kill "$SLEEP_PID" 2>/dev/null; exit 0' TERM INT
  sleep "$TIMEOUT_SEC" &
  SLEEP_PID=$!
  wait "$SLEEP_PID" 2>/dev/null
  trap '' TERM INT
  kill -TERM "$GREP_PID" 2>/dev/null
  if kill -0 "$GREP_PID" 2>/dev/null; then
    sleep 0.2
    kill -KILL "$GREP_PID" 2>/dev/null
  fi
  exit ${BASH_GREP_TIMEOUT_EXIT_CODE}
) >/dev/null 2>&1 &
WATCH_PID=$!

wait "$GREP_PID" 2>/dev/null
STATUS=$?

kill -TERM "$WATCH_PID" 2>/dev/null
wait "$WATCH_PID" 2>/dev/null
WATCH_STATUS=$?

if [ "$WATCH_STATUS" -eq ${BASH_GREP_TIMEOUT_EXIT_CODE} ]; then
  printf '[autorag] grep timed out after %ss. Narrow the target path (specific subdirectory or file), add --include/--exclude filters, or use the dedicated grep / semantic_search_local_docs / search_all_documents tools instead.\\n' "$TIMEOUT_SEC" >&2
  exit ${BASH_GREP_TIMEOUT_EXIT_CODE}
fi
exit "$STATUS"
`;
}

function buildPrependedEnv(binDir: string | undefined, env?: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
	const base: NodeJS.ProcessEnv = { ...(env ?? process.env) };
	if (binDir === undefined) return base;
	const existing = pathEnvValue(base);
	const parts = (existing ?? "").split(delimiter).filter(Boolean);
	if (parts[0] === binDir) return base;
	const nextPath = [binDir, ...parts.filter((p) => p !== binDir)].join(delimiter);
	const pathKey = Object.keys(base).find((k) => k.toUpperCase() === "PATH") ?? "PATH";
	base[pathKey] = nextPath;
	return base;
}

export function createBashGrepWrapper(options: BashGrepWrapperOptions = {}): BashGrepWrapper {
	const platform = options.platform ?? process.platform;
	if (platform === "win32") {
		return {
			binDir: undefined,
			realGrepPath: undefined,
			prependToPath: (env) => ({ ...(env ?? process.env) }),
			dispose() {},
		};
	}

	const timeoutSec = options.timeoutSec ?? DEFAULT_BASH_GREP_TIMEOUT_SEC;
	const realGrepPath = options.realGrepPath ?? resolveRealGrep(options.pathEnv ?? pathEnvValue(process.env));
	if (realGrepPath === undefined) {
		return {
			binDir: undefined,
			realGrepPath: undefined,
			prependToPath: (env) => ({ ...(env ?? process.env) }),
			dispose() {},
		};
	}

	const binDir = realpathSync(mkdtempSync(join(tmpdir(), "autorag-bash-bin-")));
	const shimPath = join(binDir, "grep");
	writeFileSync(shimPath, buildGrepShimScript(realGrepPath, timeoutSec), { mode: 0o755 });
	chmodSync(shimPath, 0o755);

	let disposed = false;
	return {
		binDir,
		realGrepPath,
		prependToPath: (env) => buildPrependedEnv(disposed ? undefined : binDir, env),
		dispose() {
			if (disposed) return;
			disposed = true;
			try {
				rmSync(binDir, { recursive: true, force: true });
			} catch {
				return;
			}
		},
	};
}
