# AutoRAG MCP Server — Agent Installation Guide (`llms-install.md`)

Follow these steps to install and register `@autorag/librarian` (`autorag-mcp` / `npx -y @autorag/librarian`) as a local MCP server in Cline, OpenCode, goose, Claude Code, Codex, Cursor, or any stdio/streamable-HTTP MCP host.

## Prerequisites

- **Node.js `>= 24.0.0`** (or **Bun `>= 1.2`**)
- **macOS, Linux, or Windows** with **>= 8 GB RAM**
- Never move, rename, edit, or delete user documents during setup.

## Step 1: Ask the user which folders to index

Before writing any config, ask the user:
1. Which absolute folder path(s) should be indexed (for example `$HOME/Documents`)?
2. Whether the MCP server should run in read-only mode (`AUTORAG_MCP_READ_ONLY=1`, recommended default for coding agents — hides `autorag.refresh`, `autorag.report`, and `autorag.convert`).

## Step 2: Install and initialize a Lite workspace (no LLM API key required)

```bash
npm install -g @autorag/librarian
autorag lite init --search-paths "/absolute/path/to/docs" --workspace "$HOME/.autorag/workspace"
# Optional: kick off background progressive indexing right away (or call autorag.refresh over MCP later).
# Even before indexing finishes, autorag.search.files, autorag.grep, and on-demand autorag.read work immediately.
autorag refresh --background-upgrade --json
```

Verify the MCP binary runs:

```bash
npx -y @autorag/librarian --help
```

## Step 3: Register the MCP server in the host

### Cline (`cline_mcp_settings.json`) / Claude Desktop / Cursor

```json
{
  "mcpServers": {
    "autorag": {
      "command": "npx",
      "args": ["-y", "@autorag/librarian"],
      "env": {
        "AUTORAG_CONFIG": "/absolute/path/to/.autorag/config.json",
        "AUTORAG_MCP_READ_ONLY": "1"
      }
    }
  }
}
```

### OpenCode (`opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "autorag": {
      "type": "local",
      "command": ["npx", "-y", "@autorag/librarian"],
      "enabled": true,
      "environment": {
        "AUTORAG_CONFIG": "/absolute/path/to/.autorag/config.json",
        "AUTORAG_MCP_READ_ONLY": "1"
      }
    }
  }
}
```

### goose (`stdio` extension)

- **Command:** `npx -y @autorag/librarian`
- **Environment variables:** `AUTORAG_CONFIG=/absolute/path/to/.autorag/config.json`, `AUTORAG_MCP_READ_ONLY=1`
- Official MCP Registry ID: `io.github.Marker-Inc-Korea/autorag`

### Claude Code / Codex

```bash
claude mcp add --transport stdio --scope local autorag \
  --env AUTORAG_CONFIG=/absolute/path/to/.autorag/config.json \
  --env AUTORAG_MCP_READ_ONLY=1 \
  -- npx -y @autorag/librarian
```

```bash
codex mcp add autorag \
  --env AUTORAG_CONFIG=/absolute/path/to/.autorag/config.json \
  --env AUTORAG_MCP_READ_ONLY=1 \
  -- npx -y @autorag/librarian
```

### Remote Streamable HTTP (optional)

For cloud agents or remote hosts, run `autorag-mcp --http` locally behind HTTPS, or connect to the Dazzi OAuth relay at `https://relay.dazziapp.com/mcp`.

## Step 4: Verify

Reload the MCP host, call `autorag.status` to confirm the index is ready, and run a test `autorag.search` query.

## Full documentation

- MCP Server reference: https://autorag-docs.nomadamas.org/agents/mcp-server/
- Coding-agent session search (`wombat` for OpenCode, goose, Claude Code, Codex, Kilo, and 15+ more): https://autorag-docs.nomadamas.org/datasources/wombat/
- Guided setup skill: `skills/autorag-lite-setup/SKILL.md`
