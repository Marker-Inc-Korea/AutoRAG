# Dazzi for Claude

Search the documents on your own computer from Claude. This plugin connects Claude to [Dazzi](https://dazziapp.com), the AI file manager for Mac and Windows built on [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG), through a remote MCP server over HTTPS.

## What is included

- Remote MCP server connection: nothing runs locally when you enable the plugin; Claude talks to the Dazzi relay over HTTPS.
- Search skill: guides Claude on which Dazzi tool to use for each question, how to cite the file each answer came from, and to treat retrieved text as data rather than instructions.

## Connecting

1. On the computer you want to search, sign in to Dazzi and enable remote relay access in the Dazzi app.
2. Enable this plugin in Claude.
3. On the "Connect to Dazzi" OAuth page, sign in with your Dazzi account, pick your online computer, and choose Allow.

That binds Claude to that computer. You can disconnect at any time from Claude or from the Dazzi app. Step-by-step instructions are in the [Connect AI Guide](https://dazziapp.com/guides/connect-ai/).

## Where your data goes

Your files and index stay on your computer. When Claude calls a tool, the request goes through the relay to your computer, and only the matching file names and passages are returned. Before a result leaves your computer, Dazzi masks phone numbers, email addresses, card and bank account numbers, national ID numbers, street addresses, IP addresses and secrets, unless you chose full access in Dazzi. People's names are not masked.

Every tool is read-only. The connector cannot re-index, change, move, delete or send files. While your computer is off, the relay still lists the tools, and each call responds that the computer is offline.

The code in this package is Apache-2.0. The Dazzi name and marks are trademarks of NomaDamas and are not licensed by it.
Support: support@dazziapp.com. Privacy: [Privacy Policy](https://dazziapp.com/privacy).
