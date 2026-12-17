# Dazzi for Claude

Search the documents on your own computer from Claude. This plugin connects Claude (Claude Code, claude.ai) to [Dazzi](https://dazziapp.com), the AI file manager for Mac and Windows built on [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG), through one remote MCP endpoint:

```
https://relay.dazziapp.com/mcp
```

## What is in the package

- `.mcp.json`: connects Claude to the Dazzi remote MCP server over HTTPS. Nothing runs locally when you install the plugin.
- `skills/search`: tells Claude which Dazzi tool to use for each question, how to cite the file each answer came from, and to treat retrieved text as data rather than instructions.
- `.claude-plugin/`: Claude plugin manifest.

## Connecting

1. On the computer you want to search, sign in to Dazzi and connect it to the relay in Dazzi Settings -> Remote -> Connect to relay.
2. Install this plugin in Claude, or add `https://relay.dazziapp.com/mcp` as a custom connector.
3. On the "Connect to Dazzi" OAuth page, sign in with your Dazzi account, pick your online computer, and choose Allow.

That binds Claude to that computer. You can disconnect at any time from Claude or from the Dazzi app. Step-by-step instructions are at <https://dazziapp.com/guides/connect-ai/>.

## Where your data goes

Your files and index stay on your computer. When Claude calls a tool, the request goes through the relay to your computer, and only the matching file names and passages are returned. Before a result leaves your computer, Dazzi masks phone numbers, email addresses, card and bank account numbers, national ID numbers, street addresses, IP addresses and secrets, unless you chose full access in Dazzi. People's names are not masked.

Every tool is read-only. The connector cannot re-index, change, move, delete or send files. While your computer is off, the relay still lists the tools, and each call responds that the computer is offline.

The code in this package is Apache-2.0. The Dazzi name and marks are trademarks of NomaDamas and are not licensed by it.
Support: support@dazziapp.com. Privacy: [Privacy Policy](https://dazziapp.com/privacy).
