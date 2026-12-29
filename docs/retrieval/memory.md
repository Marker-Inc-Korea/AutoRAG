---
title: "Retrieval memory"
description: "How AutoRAG remembers past conversations on demand via Wombat and logs ranking runs for learning-to-rank."
---

# Retrieval memory

AutoRAG remembers past conversations on demand through **Wombat-backed session memory** (`search_past_chats` / `read_past_chat` over local Pi/Dazzi session logs), rather than pushing snippets into every prompt.

## Learning-to-rank log

Beside the configured `memoryPath` (default `~/.autorag/memory.json`), `<memoryPath>.ranking.db` records each search run's candidate pool (cited or not), the serve-time rank and score of every retrieval channel, where the model was shown each candidate, and outcome labels. Chunk text is not stored. Logging never reorders search results; only an opt-in trained model does. See [learning-to-rank.md](learning-to-rank.md).

## Exporting ranking data

Use `autorag memory export-ltr` to export `<memoryPath>.ranking.db` as LightGBM LambdaRank files:

```bash
autorag memory export-ltr --output ./ltr --valid-fraction 0.2
```
