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

## `himalaya`: your own mailbox

The agent sends email from the mailbox you already connected for search. Mail search (`mailcrawl`) and this channel
share one [Himalaya](https://github.com/pimalaya/himalaya) account, so one login gives both: read and write.

```json
{ "kind": "himalaya", "account": "gmail" }
```

| Field | |
|---|---|
| `account` | The Himalaya account name (`himalaya account list`), the same one your `mailcrawl` connection uses. |
| `mode` | `send` (default) sends the message. `draft` only saves it to your Drafts mailbox and sends nothing; you send it yourself. |
| `binaryPath` | Optional path to `himalaya`. |
| `himalayaConfig` | Optional Himalaya config file, if it is not in Himalaya's default place. |

There is no secret here. The account's password stays where Himalaya keeps it (its `password.command`, normally the
OS keychain) and AutoRAG never reads it. `autorag connect mail --email you@example.com` logs in once and writes both
this channel and the `mailcrawl` search connection.

Each send takes `to` (1-10 addresses) and a one-line `subject`. The mail goes out from your own address, so the
approval dialog is the only thing between the model and your name: read the recipients and the text. Success needs
Himalaya's receipt to say the message was sent; anything else is reported as unconfirmed, and a failure shows
Himalaya's own error. A copy lands in your Sent mailbox the way Himalaya is configured to keep one.

## Approval

Every send is shown to you before it goes, one message at a time, with the channel, recipients, subject, and the
full text. You choose **Allow once**, **Deny**, or **Deny and tell the model what to do instead**. This is the same
in every [permission mode](permissions.md): `full` lets the agent change files, it is not consent to send. There is
no "allow all", no setting that skips the question, and no decision model (Jev) judging it.

- A session with nobody to answer (`autorag search`, the MCP server) cannot send at all; the model is told why.
- A message too long to show whole (over 8000 characters) is not sent; the model is told to shorten it.
- A denied send is not retried within the request. A failed send is reported, not repeated: a send cannot be undone.

## Out of scope

Automation agents (`manage_automations`) and the MCP server never get `send_message`.
