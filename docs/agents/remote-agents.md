---
title: "Always-on cloud agents"
description: "Serve AutoRAG to Claude Duet, OpenAI dots, Grok Bot, and Meta Muse by URL through an HTTPS tunnel."
---

# Always-on cloud agents

Hermes, Claude Code, and Codex start `autorag-mcp` as a local child process over
stdio. Always-on personal agents (Grok Bot, OpenAI dots, Claude Duet, Meta Muse)
run in their vendor's cloud and connect to an MCP server **by URL**.
`autorag-mcp --http` is that URL: the same tools as stdio, served over streamable
HTTP, with your index staying on your machine. The agent's model reads the chunks
a search returns, so they go wherever that agent runs. See
[MCP server (Lite)](mcp-server.md) for the stdio transport and the full tool list.

## Using the Dazzi app

If you use the Dazzi app, it runs all of this for you: no terminal, no
`cloudflared` to start by hand.

1. Open **Settings → MCP Servers → Cloud agents** and turn on **Allow cloud agents**.
2. The app starts the read-only search server and its own Cloudflare tunnel, then shows an address
   (`https://<words>.trycloudflare.com/mcp`). **Copy address** and give it to the agent as described under
   [Per agent](#per-agent).
3. Agents that sign in through a page you approve never need the owner token. **Copy token** is for an agent that asks
   for a bearer token or header; **Reset token** disconnects every agent connected so far.
4. **Let agents change files and the index** is off by default. Turn it on only for an agent you trust.

This is **not** the app's **Remote Access** page. Remote Access serves the Finder
window to a person on a phone or another computer behind a pairing code; Cloud
agents serve search tools to an agent behind an owner token. They are separate
switches with separate tunnels, domains, and credentials, and a browser paired
through Remote Access cannot read or reset the agent token.

The temporary address changes every time the tunnel starts, so an agent you
connected earlier loses it. For an address that stays, open **Use my own domain**
and enter a hostname on a domain whose DNS is in Cloudflare.

## Start the server

The rest of this page is for running the server without the Dazzi app (for
example on a headless machine, or from the `autorag` package alone).

```bash
export AUTORAG_MCP_TOKEN="$(openssl rand -base64 32)"   # optional; see "Owner token"
autorag-mcp --http --port 8765                           # http://127.0.0.1:8765/mcp, read-only
```

Cloud agents cannot reach `127.0.0.1`. Put an HTTPS tunnel or reverse proxy in
front and tell the server its public origin. That turns on the OAuth endpoints
connector-only clients need and widens the Host/Origin allowlist to that host:

```bash
cloudflared tunnel --url http://127.0.0.1:8765           # prints https://<random>.trycloudflare.com
autorag-mcp --http --port 8765 --public-url https://<random>.trycloudflare.com
```

A quick tunnel's URL changes on every start; use a named tunnel (or Tailscale
Funnel, ngrok with a reserved domain) for a stable one. Index first
(`autorag lite refresh`): the server serves what the index already holds.

| Flag / env | Effect |
| --- | --- |
| `--http` | Serve streamable HTTP instead of stdio. |
| `--host HOST` | Bind interface (default `127.0.0.1`). A non-loopback host without `--public-url` is refused. |
| `--port PORT` | Port (default `8765`; `--port 0` picks a free one). |
| `--public-url URL` / `AUTORAG_MCP_PUBLIC_URL` | HTTPS origin agents reach you at. Enables OAuth and the Host/Origin allowlist for it. |
| `--allow-write` | Also offer `autorag.refresh`, `autorag.report`, and `autorag.convert`. Default is **read-only**: a remote agent gets search and evidence only. |
| `--agent` / `AUTORAG_MCP_AGENT` | Also offer the model-backed librarian ask tool (supports explicit route modes `auto`, `local`, `organize`, `extra`, `config`; mutating modes stay blocked unless `--allow-write` is set). |
| `--check URL` | Replay a cloud agent's connect sequence against `URL` (see below). |
| `--json` | With `--check`, print one JSON document. |
| `AUTORAG_MCP_TOOLS` | Comma-separated exact tool allowlist (same as stdio). |
| `AUTORAG_MCP_TOKEN` | Owner token, at least 32 characters. |

### Owner token

One secret opens everything. Without `AUTORAG_MCP_TOKEN`, the server creates a
random one at `$AUTORAG_HOME/mcp-http-token` (mode 0600) and prints only the path.
It is:

- the `Authorization: Bearer <token>` credential for clients that can send a header (Claude Code, Codex, Hermes, and
  Grok Bot's custom-header option);
- what you type on the consent page when an agent connects through OAuth;
- the key every OAuth token is signed with. **Rotating it revokes every issued token.**

### What the server enforces

- Every `/mcp` request needs a valid bearer token (constant-time compare); `/healthz` answers `{"ok":true}` and nothing else.
- `Host` must be loopback or the public URL's host; a browser `Origin` must be the public origin (DNS-rebinding guard).
- OAuth (only with `--public-url`): dynamic client registration for public clients, authorization code + PKCE `S256`
  only, https (or loopback) redirect URIs only, the redirect must be one registered for that client, tokens are bound to
  the `/mcp` resource, codes are single use and live 60 s, access tokens 1 h, refresh tokens 30 d. The consent page
  throttles wrong owner tokens (5 per minute) and refuses framing (`x-frame-options: DENY`).
- Request bodies over 1 MiB are refused.
- Secrets in tool answers (API keys, passwords, one-time codes) are masked as `[REDACTED:<rule>]` before they reach the agent. Set `privacy.redactMcp` to `false` (or `AUTORAG_REDACT_SECRETS=0`) to turn that off; see [`privacy`](../reference/configuration.md#privacy).
- Tokens are stateless HMACs, so a restart keeps them valid; there is no per-token revocation other than rotating the owner token.

### Check the URL before you paste it into a vendor dialog

```bash
autorag-mcp --check https://<public>/mcp          # human-readable; exit 1 if any step fails
autorag-mcp --check https://<public>/mcp --json   # one JSON document
```

`--check` replays what a connector-only agent does before its first tool call: the
401 challenge, the protected-resource and authorization-server metadata (and that
they name the URL you gave), client registration, the consent page, and, if
`AUTORAG_MCP_TOKEN` (or the stored token file) is available, a real `tools/list`.
It catches a tunnel pointing at the wrong port or a `--public-url` that does not
match the tunnel, which a vendor dialog reports only as "couldn't connect". It
never types the owner token into the consent page and never prints it. Exposed
write tools are a warning, not a failure.

### Reach it through a Dazzi relay

Instead of a tunnel you run yourself, `autorag-mcp` can dial out to a Dazzi relay and serve
agents through an end-to-end encrypted channel. It works in any mode (stdio or `--http`) and
needs no inbound port.

```bash
autorag-mcp --relay https://<relay> --relay-account-token <account token>
```

| Flag | Environment variable | Meaning |
| --- | --- | --- |
| `--relay URL` | `AUTORAG_RELAY_URL` | The relay to connect to. The other relay options need it. |
| `--relay-account-token TOKEN` | `AUTORAG_RELAY_ACCOUNT_TOKEN` | Your account's bearer token for the relay. Required. |
| `--relay-agent-token TOKEN` | `AUTORAG_RELAY_AGENT_TOKEN` | Optional. Bearer token an agent presents on the per-gateway `/agent/<gateway id>/mcp` path. |
| `--relay-gateway-id ID` | `AUTORAG_RELAY_GATEWAY_ID` | The name this gateway is reachable as. Default `autorag-<hostname>`. |
| `--relay-access-mode MODE` | `AUTORAG_RELAY_ACCESS_MODE` | `pii-redacted` (default) removes personal data from what leaves your machine; `full-access` does not. |
| `--relay-link-code` | | Print a one-time code that pairs an AI app with the running gateway, then exit. |

A flag wins over its environment variable. The device identity is created on first use and kept
owner-only at `$AUTORAG_HOME/relay-identity.json`.

#### One address for every AI app

Every AI app adds the same server URL, `https://<relay>/mcp`. The relay is an OAuth 2.1
authorization server (discovery, dynamic client registration, client ID metadata documents,
PKCE), so Claude, ChatGPT and Grok detect the sign-in on their own. On the relay's "Connect to
Dazzi" page, choose Continue with Dazzi and sign in with the Dazzi account the gateway uses
(`--relay-account-token`); the page lists that account's online computers, and you pick this one.
Without signing in there, open "Use a connection code instead" and enter a code from this computer:

```bash
# with the gateway above still running
autorag-mcp --relay https://<relay> --relay-account-token <account token> --relay-link-code
```

A code lasts ten minutes. Either way the app is bound to this one gateway, which answers it with its
own access mode (`pii-redacted` by default), read-only, and only on `/mcp`. While the computer is
offline the relay still answers the MCP handshake with the last tool list, and tool calls return
an error that says the computer is offline. `--relay-agent-token` is no longer needed for this
path.

## Per agent

The vendor steps below come from each vendor's own documentation and were **not
executed against the vendor's cloud** (those need an account on each service).
Compatibility is verified at the protocol level in
[`test/mcp/http.test.ts`](https://github.com/Marker-Inc-Korea/AutoRAG/blob/main/test/mcp/http.test.ts)
and over a real Cloudflare tunnel with real Claude Code, Codex, and Hermes clients.

### Claude Duet (and Claude / Cowork)

Duet inherits the connectors on your Claude account. Claude connects from
Anthropic's cloud, so the URL must be public. In **Customize > Connectors > Add
custom connector**: URL `https://<public>/mcp`, authentication **Sign in now**,
OAuth client **Register automatically** (this server supports dynamic
registration, not client-ID metadata documents). Approve on the AutoRAG consent
page with the owner token. Claude's optional "Request headers" beta can send
`Authorization: Bearer <owner token>` instead of OAuth.

Claude Code and Desktop's local config:
`claude mcp add --transport http autorag https://<public>/mcp --header "Authorization: Bearer $AUTORAG_MCP_TOKEN"`.

### OpenAI dots (ChatGPT / Codex plugins)

A dot uses the plugins on your ChatGPT account. In ChatGPT **Plugins > + > Add
custom MCP server**, enter `https://<public>/mcp` and choose OAuth. ChatGPT cannot
send a custom API key, so OAuth is required; this server publishes the
protected-resource and authorization-server metadata ChatGPT discovers, and
registers it dynamically. Then **Create as a plugin**; ask the dot to use AutoRAG.
Codex on your computer can use the header form:
`codex mcp add autorag --url https://<public>/mcp --bearer-token-env-var AUTORAG_MCP_TOKEN`.

### Grok Bot

Copy-paste prompt:
[`plugins/remote-agents/connect/grok-bot.md`](https://github.com/Marker-Inc-Korea/AutoRAG/blob/main/plugins/remote-agents/connect/grok-bot.md).

Ask a Bot to add a custom MCP server (or use Plugins and paste the URL). Give it
`https://<public>/mcp`, then either sign in through OAuth or add the header
`Authorization: Bearer <owner token>`. All of an account's Bots share one cloud
computer and the connected apps, so a connected AutoRAG is visible to every Bot
on that account; connect it read-only (the default) and keep it off accounts you
share.

### Meta Muse

Copy-paste prompt:
[`plugins/remote-agents/connect/muse.md`](https://github.com/Marker-Inc-Korea/AutoRAG/blob/main/plugins/remote-agents/connect/muse.md).

Ask Muse in chat to create a custom connector for an MCP server at
`https://<public>/mcp`. Muse keeps credentials in its Secure Credentials Store.
Prefer the OAuth sign-in (the owner token is typed only on your own consent page);
Meta does not review custom connectors, so keep the server read-only.

A read-only server exposes, among others, `autorag.search`,
`autorag.search.files`, `autorag.status`, `autorag.datasources.list`,
`autorag.datasources.get`, `autorag.evidence`, `autorag.duplicates`, and
`autorag.convert.formats`. It does not expose `autorag.refresh`, `autorag.report`,
or `autorag.convert` unless you start it with `--allow-write`.

## Dazzi relay

Instead of waiting behind a tunnel, `autorag-mcp` can connect out to a Dazzi
relay, in stdio or `--http` mode. Agents then reach a gateway on this machine
through the relay. `POST /mcp` serves the read-only tools, and four REST routes
answer from the same index: `GET /api/status`, `POST /api/search`,
`POST /api/files` (file names), and `POST /api/read` (a file inside a search
root). The gateway is always read-only and serves every read-only tool:
`--allow-write`, `--agent`, and `AUTORAG_MCP_TOOLS` do not apply to it.

```bash
export AUTORAG_RELAY_ACCOUNT_TOKEN=...   # your relay account token
export AUTORAG_RELAY_AGENT_TOKEN=...     # the token agents must present
autorag-mcp --relay https://<relay host>
```

| Flag / env | Effect |
| --- | --- |
| `--relay URL` / `AUTORAG_RELAY_URL` | Relay to connect to. Turns relay mode on; the other relay options are refused without it. |
| `--relay-account-token TOKEN` / `AUTORAG_RELAY_ACCOUNT_TOKEN` | Your account's bearer token for the relay. Required. |
| `--relay-agent-token TOKEN` / `AUTORAG_RELAY_AGENT_TOKEN` | Bearer token every agent request must carry; anything else gets `401`. Required. |
| `--relay-gateway-id ID` / `AUTORAG_RELAY_GATEWAY_ID` | Name this gateway is reachable as (default `autorag-<hostname>`). |
| `--relay-access-mode MODE` / `AUTORAG_RELAY_ACCESS_MODE` | `pii-redacted` (default) runs every response through the PII redactor; `full-access` returns it unchanged. |

A flag wins over its variable. Prefer the variables for the two tokens, because
a flag's value shows in the process list. On first use the server writes this
device's relay identity (a device id and key pair) to
`$AUTORAG_HOME/relay-identity.json` (mode 0600). A request reaches the gateway
either as an RPC call from a peer that completed the end-to-end encrypted
handshake with this device, or as an HTTP request the relay forwards for an
agent that called it over HTTPS. Both pass the agent-token check and the access
mode.

## Limits

- The server serves one corpus, yours. There are no per-user accounts: anyone holding the owner token (or a token
  issued by it) can search everything the config indexes. Do not hand a shared agent the token.
- A Duet/dots/Muse/Grok Bot request reaches you only while the server and tunnel are up. The agents run in the cloud,
  your index does not.
- Datasource tools (Slack, Kakao, mail, ...) are exposed like any other search tool. Leave datasources you would not
  show a cloud model out of the config you serve, or narrow with `AUTORAG_MCP_TOOLS`.
