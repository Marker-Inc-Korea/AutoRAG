# Dazzi in the Claude, ChatGPT and Grok app directories: submission kit

Nothing here has been submitted. This directory is the prep; the plugin itself is [`../dazzi`](../dazzi).

Every directory gets the same server: `https://relay.dazziapp.com/mcp`, OAuth 2.1 (discovery, DCR, CIMD, PKCE S256),
one read-only tool set, served by the user's own computer through the Dazzi relay.

## Verified (staging relay on workers.dev, December 2026)

| Check | Result |
| --- | --- |
| claude.ai, Add custom connector with only the URL | Detects OAuth, picks CIMD (`claude.ai/oauth/mcp-oauth-client-metadata`), connects; 17 tools listed (10 on the read-only demo computer) |
| ChatGPT, Add custom MCP server with only the URL | Discovers auth, registration and token URLs; connects through CIMD (`chatgpt.com/oauth/client.json`); the plugin is also usable by the dot |
| grok.com, Add a custom connector with only the URL | Registers through DCR and connects; usable by Grok Bot |
| Continue with Dazzi, then pick a computer (no link code) | In Claude, ChatGPT and Grok: the consent page's "Continue with Dazzi" opens Dazzi sign-in (`client=relay`, PKCE), Dazzi returns only the email, the relay lists that account's online computers, and after Allow each app answered a question from the chosen computer's files |
| Real questions in each app | Claude, the ChatGPT dot and Grok Bot each found, opened and summarised a real document through the connector |
| Reviewer sign-in (`RELAY_REVIEW_LOGINS`) | The consent page's "Reviewer sign-in" logs a reviewer into the demo computer with a username and password: no MFA, no email code, no link code |
| The 8 review cases in `../dazzi/plugin.json`, typed into Claude as the reviewer | 5/5 positive answered from the right file with the expected facts; 3/3 negative did not act (no delete, no send, no tool call for a general question) |
| `claude plugin validate plugins/dazzi` | Passes with no directory warnings |
| Tool annotations | Every tool has a `title` and explicit `readOnlyHint`, `destructiveHint` and `openWorldHint` |

Found along the way and fixed: the relay called the global `fetch` unbound, which Workers reject ("Illegal invocation"),
so every CIMD client (Claude, ChatGPT) failed with "Unknown client_id" until it was fixed.

## The review computer (needed by all three)

Reviewers need a computer that is always on and serves fictional data.

1. A machine that stays awake (a small Mac mini or a Linux VM) with `@autorag/librarian` installed.
2. Copy [`demo-corpus/`](demo-corpus) to a neutral path, for example `~/Documents/Bright Petal Studio`. The path shows up
   in answers, so do not use a scratch or home path that names a person.
3. `AUTORAG_HOME=<dedicated home> autorag lite init --search-paths <that folder>` and `autorag lite refresh`.
4. Run the gateway as a service, with a dedicated Dazzi account (not a person's):
   `autorag-mcp --http --relay https://relay.dazziapp.com --relay-account-token <review account token> --relay-gateway-id dazzi-review-demo`.
5. Set the relay secret `RELAY_REVIEW_LOGINS` to
   `[{"username":"reviewer","passwordSha256":"<sha256 hex of the password>","accountId":"<review account email, lowercase>","gatewayId":"dazzi-review-demo"}]`.
   Give reviewers the username and password, the URL `https://relay.dazziapp.com/mcp`, and this instruction: "On the
   Connect to Dazzi page, open Reviewer sign-in, enter the username and password, and choose Allow."
6. Keep it running for later reviews; both Anthropic and OpenAI re-test after updates.

## Claude (Connectors Directory)

Submit at the directory portal (`claude.ai/directory/manage`, organization admin).

- Server URL: `https://relay.dazziapp.com/mcp`, universal (the same for every user), OAuth.
- Name "Dazzi", icon `../dazzi/assets/logo.png`, short description from `../dazzi/plugin.json`.
- Docs `https://dazziapp.com/guides/connect-ai/`, privacy `https://dazziapp.com/privacy`, support `support@dazziapp.com`.
- Test account: the reviewer login above.
- Claude Code plugin: already listed in this repo's marketplace (`claude plugin install dazzi@autorag`).

## OpenAI (ChatGPT plugin, shared with dots and Codex)

Submit at `platform.openai.com/plugins`; an organization owner (or Apps Management Write role) must do it.

- ZIP: the contents of `../dazzi` (root `plugin.json` with `extensions.com.openai`, `mcp.json`, `skills/`, `assets/`).
  No credentials are in it, as OpenAI requires.
- Review cases: 5 positive and 3 negative are in `plugin.json`, written against the demo corpus.
- Still needed:
  - a demo video URL (`review.demo_recording_url`, required for MCP review): record the reviewer connecting in ChatGPT
    and running cases 1 and 2;
  - organization verification;
  - domain verification: set the relay secret `OPENAI_APPS_CHALLENGE` to the token the portal shows; the relay serves it
    at `https://relay.dazziapp.com/.well-known/openai-apps-challenge`;
  - reviewer credentials, entered in the portal (Review information), never in the ZIP;
  - country list (`publication.countries`) if the launch is limited.

## Grok

- grok.com connectors have no public catalog submission today; users add the URL as a custom connector
  (steps in the guide), which works now.
- Grok Build's marketplace (`xai-org/plugin-marketplace`) takes a pull request adding one entry to
  `.grok-plugin/marketplace.json`. A `url` source clones a whole repository pinned to a full commit SHA and has no
  subdirectory option, so the plugin needs its own repository whose root is `../dazzi` (for example
  `NomaDamas/dazzi-plugin`). Entry to propose:

  ```json
  {
    "name": "dazzi",
    "description": "Search the documents on your own computer from Grok through Dazzi: read-only, OAuth sign-in, personal data masked on your computer.",
    "category": "productivity",
    "source": { "source": "url", "url": "https://github.com/NomaDamas/dazzi-plugin.git", "sha": "<40-char commit sha>" },
    "homepage": "https://dazziapp.com/guides/connect-ai/",
    "keywords": ["dazzi", "dazzi-finder"]
  }
  ```

## Blockers before any submission

1. Merge and deploy the relay change, then set `RELAY_OAUTH_SECRET` (and `RELAY_REVIEW_LOGINS`) on production
   `relay.dazziapp.com`. Until then the URL in the plugin answers 404 on `/mcp`.
2. Publish the privacy policy update (NomaDamas/Dazzi) and the `/guides/connect-ai/` page (NomaDamas/Dazzi-landing-page).
3. Deploy the Dazzi `relay` sign-in client (NomaDamas/Dazzi) to `api.dazziapp.com`. The relay sends people there
   (`DAZZI_AUTH_URL`, default `DAZZI_API_URL`); it redirects back only to `https://relay.dazziapp.com/oauth/dazzi/callback`.
4. Release the Dazzi app with grant support for AI apps (NomaDamas/AutoRAG-app), so a computer signed in to Dazzi and
   connected to the relay can serve them. The app serves its file search and list tools, read-only and masked.
   Release `@autorag/librarian` too, for gateways run from the command line.
5. Stand up the always-on review computer above.
