#!/usr/bin/env bash
set -euo pipefail

workspace=$(mktemp -d)
tar --exclude=.git --exclude-vcs-ignores --exclude=node_modules --exclude=dist -cf - . | tar -xf - -C "$workspace"
cd "$workspace"

bun install --frozen-lockfile
bun run lint
bun run typecheck
bun run test
bun run build
