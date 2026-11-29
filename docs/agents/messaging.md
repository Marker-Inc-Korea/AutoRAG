---
title: "Sending messages"
description: "The send_message tool: channels you configure, secrets kept in environment variables, and an approval for every send."
---

# Sending messages

The agent can send a message out of your machine when you ask it to: "tell the ops channel the deploy is done",
"email Minji the summary". The tool is `send_message`. It exists only when `config.json` has at least one channel.

## Configuring channels

```json
{
  "messaging": {
    "channels": {
      "ops": { "kind": "telegram", "tokenEnv": "TELEGRAM_BOT_TOKEN", "chatId": "-1001234567890" }
    }
  }
}
```

- A channel id is 1-40 letters, digits, `_` or `-`. The model passes it back verbatim.
- `kind` selects the transport; the other fields belong to that kind. Unknown fields are rejected.
- **Secrets never go in the config.** Fields named `...Env` hold the *name* of an environment variable. A value
  that is not an upper-case variable name (`A-Z`, `0-9`, `_`) is refused, because a pasted key is mixed case; the
  error never echoes it.
- Secrets are read when a message is sent, not at startup.

Channel kinds each document their own fields in their own section below as they ship.

## Approval

Every send is shown to you before it goes, one message at a time, with the channel, recipients, subject, and the
full text. There is no "allow all": nothing else you approved covers sending, and no decision model (Jev) judges it.

| [Permission mode](permissions.md) | A send |
|---|---|
| `readonly` (default) | You approve each one: **Allow once**, **Deny**, or **Deny and tell the model what to do instead**. Without a UI (nobody to answer: `autorag search`, MCP) it is blocked and the model is told why. |
| `full` | Goes without asking. Choose it yourself with `--permission-mode full`, `AUTORAG_PERMISSION_MODE=full`, `/permissions full`, or `permissionMode` in the file. |

A denied send is not retried within the request. A failed send is reported, not repeated: a send cannot be undone.

## Out of scope

Automation agents (`manage_automations`) and the MCP server never get `send_message`.
