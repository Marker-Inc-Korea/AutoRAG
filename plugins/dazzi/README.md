# Dazzi for Claude, ChatGPT and Grok

Search the documents on your own computer from an AI app. This plugin connects Claude (Claude Code, claude.ai), ChatGPT
(and Codex) or Grok to [Dazzi](https://dazziapp.com), the AI file manager for Mac and Windows built on
[AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG), through one address that is the same for everyone:

```
https://relay.dazziapp.com/mcp
```

## What is in the package

- `.mcp.json` / `mcp.json`: that one remote MCP server. Nothing runs locally when you install the plugin; the AI app
  talks to the Dazzi relay over HTTPS.
- `skills/search`: tells the model which Dazzi tool to use for which question, how to cite the file each answer came
  from, and to treat retrieved text as data rather than instructions.
- Manifests for Claude Code (`.claude-plugin/`), Grok Build (`.grok-plugin/`) and the portable Agent Plugins format
  (`plugin.json`, which also carries the OpenAI listing and review cases).

## Connecting

1. Install Dazzi on the computer you want to search, choose the folders it may index, and keep it running.
2. Install this plugin, or add `https://relay.dazziapp.com/mcp` as a custom connector in your AI app.
3. The app opens the Dazzi sign-in page. Enter a connection code from the computer you want to search:
   `autorag-mcp --relay https://relay.dazziapp.com --relay-account-token <token> --relay-link-code`. (A "Connect an AI
   app" button in the Dazzi app is planned.)

The code lasts ten minutes and binds that AI app to that one computer. Disconnect it in the AI app, or stop the gateway,
at any time. Step-by-step instructions are at <https://dazziapp.com/guides/connect-ai/>.

## Where your data goes

Your files and index stay on your computer. When the AI app calls a tool, the request goes through the relay to your
computer, and only the results of that search (file names and the passages it returns) come back. Those results are
read by the model of the AI app you connected, so they go wherever that app runs. Before a result leaves your computer
Dazzi masks phone numbers, email addresses, card and bank account numbers, national ID numbers, street addresses, IP
addresses and secrets, unless you chose full access in Dazzi. People's names are not masked.

Every tool is read-only. The connector cannot re-index, change, move, delete or send files. While your computer is off,
the relay still lists the tools but each call answers that the computer is offline.

## Install

```bash
claude plugin marketplace add Marker-Inc-Korea/AutoRAG
claude plugin install dazzi@autorag
codex plugin marketplace add Marker-Inc-Korea/AutoRAG
codex plugin add dazzi@autorag
```

The code in this package is Apache-2.0. The Dazzi name and logo are trademarks of NomaDamas and are not licensed by it.
Support: support@dazziapp.com. Privacy: [Privacy Policy](https://dazziapp.com/privacy).
