# Jira

Search your Jira Cloud issues together with the rest of your documents, from an index on your own computer. It covers issues, comments, sprints, epics, and recent status changes.

- **Read only.** It never changes anything in Jira.
- **Your token stays with you.** It is kept in your OS Keychain and sent only to Atlassian.
- **You see only what your account can see.** Jira applies your own permissions to every request.
- **Needs AutoRAG 2.21.0 or later.** Earlier versions have no extensions.
- **Jira Cloud only.** Use an address that ends in `.atlassian.net`. Jira Data Center and custom domains are not supported.

## What you can ask

- "Why did we postpone the login rewrite?"
- "Which of my issues are due this week?"
- "What did the team decide in the comments on KAN-12?"

## Setup

1. Open [API tokens](https://id.atlassian.com/manage-profile/security/api-tokens) in your Atlassian account and choose **Create API token with scopes**.
2. Give it a name and an expiry date, then choose **Jira**.
3. Select only `read:jira-work` and `read:jira-user`, create the token, and copy it. It is shown once.
4. Enter your Jira address, the email of that Atlassian account, and the token.
5. Run the connection check.
6. Run `autorag refresh`. If the AutoRAG terminal screen or MCP server was already open, restart it so that it finds the new source.

A token without scopes also works, but it can do everything your account can do, so a token with the two read scopes is safer.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| Projects | all you can see | Project keys such as `KAN` |
| Months Back | 6 | Only issues updated in this period; `0` means no limit |
| Only My Issues | on | Issues you are assigned to, reported, or watch |
| Include Restricted Issues and Comments | on | See below |
| Token Expiry Date | empty | Adds a warning to each refresh from 14 days before; see [Limits](#limits) for how to read it |

**Restricted content.** Issues with a security level, comments limited to a group or role, and internal notes are included when you can see them in Jira, and are labelled as restricted. Turn the setting off to keep them out of the index. Linked and parent issues are then shown by key only, because Jira does not say whether those are restricted. The file name of an attachment stays even if it was added in a restricted comment.

## Dates

An AI app can narrow a search by due date with the `due` filter (`2027-01-08` for a day, `2027-01` for a month). If it does not use the filter by itself, name it in your question. It can also narrow by when an issue was last updated with `since` and `until`.

Without embeddings, which AutoRAG leaves off by default on Macs with less than 24 GB of memory, a search finds only issues that share a word with the question. "What changed last week?" can then find nothing even with the right dates. Every issue contains the words `Status` and `Due`, so searching for one of them together with the dates lists them, up to the number of results asked for (at most 100 over MCP).

## Helping AutoRAG choose Jira

AutoRAG picks sources by a short description, and for an extension it sees only the title, "Jira issues: tasks, bugs, due dates, comments". Tell it what your Jira holds by adding a description to your AutoRAG `config.json`:

```json
{ "datasources": { "jira": { "description": "Bugs, tasks, due dates and decisions of the payments and login projects" } } }
```

Quick find (`autorag lite find`) also shows Jira only when `config.json` has such an entry; `"jira": true` is enough. Other searches do not need it.

To search one project, use the `project` filter with its key, such as `KAN`. A scope such as `/jira/default/projects/KAN` finds nothing in AutoRAG 2.21.0.

## When the token stops working

- A token lasts at most 365 days. Create a new one and enter it again.
- Atlassian has announced that tokens unused for 90 days will be revoked.
- Your organization can block API tokens. If so, ask your Atlassian administrator; do not work around it.

## Limits

- Every refresh reads all matching issues again. Issues you can no longer see disappear at the next successful refresh. If a project you listed in Projects is gone or hidden from you, Jira may reject the whole search and the previous index stays; remove that key from Projects.
- One refresh holds up to about 15 MB of text. If your issues do not fit, the refresh stops, keeps the previous index, and reports how far back it could reach and at which issue it stopped, so that no issue disappears silently. Choose fewer Projects, lower Months Back, or keep Only My Issues on. As a guide, narrow the settings once they select more than about 2,000 issues; the limit depends on how long the issues and comments are.
- The index is updated when you run `autorag refresh`. AutoRAG 2.21.0 does not start it on a schedule by itself. If you schedule it yourself, use `autorag lite refresh --method datasources`: it exits with 1 when a source fails, while `autorag refresh` exits with 0 and reports the failure only in its output.
- AutoRAG 2.21.0 prints only `ok=false` for a source that failed. To read why, or to see the token expiry warning, run `autorag lite refresh --method datasources --json`.
- Each issue shows its last 5 status changes.
- Attachments are listed by file name only. Their contents are not read.
- Account email addresses are not collected, and a display name that is an email address is cut at the `@`. An email address that someone typed in an issue or comment stays in the text.
- Changes in Jira appear after the next refresh, so check Jira itself when you need the current state.

## Removing it

`autorag ext remove jira` deletes the extension and its token from your keychain. The index stays in `.autorag/datasources/jira/` inside your workspace; delete that folder too if you no longer want the copied issue text on your computer. Revoke the token on the API tokens page above.

## Compared with Atlassian's MCP server

Atlassian's official MCP server lets an AI app search Jira live, and it can also create and edit issues. If Jira is all you need, use that. This extension is for finding Jira issues alongside your other documents, from a read-only index on your computer.
