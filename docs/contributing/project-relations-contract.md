# Project relations contract v1, revision 2

This is the team's implementation contract for a proposed feature. It does not register CLI commands, change retrieval, call a model, or modify the repository's contribution rules. Upstream feature discussion and the final feature PR remain separate steps.

## Files and ownership

| Owner | Boundary |
| --- | --- |
| Team lead / Codex | `src/project-relations/types.ts`, `ports.ts`, `versions.ts`; model adapter, citation validation, workflow service |
| A | `ProjectRetrieval`: anchor preparation, candidate collection, existing-engine integration, scoped search |
| B | `RelationsRepository` and its factory: resource registration, persistence, overrides, scope calculation; evaluation fixtures and runner |
| CLI implementer / Claude | CLI registration, argument validation, service injection, JSON rendering, user documentation, CLI tests |

Only the lead changes shared contracts. Implementations belong in separate files. The CLI imports domain services, while domain contracts never import `CommandContext`. Each implementer branches from the same contract commit in their own clone. Do not create Git worktrees.

Revision 2 adds explicit clue origin/header kinds, workspace resource listing, current-source observation, and verified context observation. The CLI JSON envelope remains schema version 1. A and B must update their implementations to the revised ports; this is a team development contract, not an already deployed API.

## Commands and service boundary

| Proposed CLI | `RelationsServices` method |
| --- | --- |
| `relations project add --input FILE` | `addProject({ workspacePath, draft })` |
| `relations project list` | `listProjects({ workspacePath })` |
| `relations build --project ID` | `buildRelations({ workspacePath, projectId, ... })` |
| `relations show --project ID [--query TEXT]` | `searchProject({ workspacePath, projectId, ... })` |
| `relations correct --project ID --resource ID --state include\|exclude\|auto` | `setOverride({ workspacePath, projectId, resourceId, state })` |

These commands are proposals, not existing commands. The CLI implementer must register new flags in the existing allowlist. `build` is an explicit relation-discovery operation; it does not run indexing. Existing `refresh` behavior stays unchanged. An omitted query in `show` previews the stored scope without running a search or model call. A supplied query uses A's shared retrieval integration.

The CLI receives `RelationsServices` and a workspace/config resolver as dependencies. Tests may inject plain async functions. `ProjectDraft` contains user-provided source kinds, paths, optional selections, and project information; it never requires the user to know resource IDs or hashes. The lead's `addProject` service calls A's `prepareAnchors`, computes project identity/context, and calls B's `saveProject`.

## Workspace, identity, and versions

The CLI resolves configuration once and passes an absolute `workspacePath`. Use the existing resolution order: `--workspace`, `AUTORAG_WORKSPACE`, configuration, then current directory. Configuration-relative paths retain existing resolution semantics. Repository methods are bound to this workspace through `RelationsRepositoryFactory`.

B stores its state under `<workspacePath>/.autorag/project-relations/state.json`. It may maintain an internal storage schema version; never reset unknown or corrupt state to an empty database. Production home/config/memory are not QA paths.

- B issues UUID resource IDs. The canonical local locator is the identity key inside a workspace. Re-registering it with a new content hash preserves its resource ID and overrides. Reject conflicting source kinds for the same locator instead of silently creating another identity.
- A resolves local locators to workspace-relative lexical absolute paths while preserving case and Unicode. Resource identity and stored locators must not be rewritten or merged by `realpath`, and copies must not be merged by content hash. Opaque datasource IDs are not OS paths.
- MinSync may return a canonicalized `source`. Prefer `metadata.virtualPath` followed by `loadMirrorIndex(workspace).entries[virtualPath].sourcePath` from the persisted mapping that produced the result; do not regenerate virtual prefixes or use `resolveVirtualSource` as a lexical-path restorer, because it canonicalizes paths again. Compare the recovered lexical locator first. If aliases still differ, a read-only `realpath` comparison against B's registered resource metadata is allowed only as a lookup. A unique match resolves to the existing UUID without rewriting its locator. Multiple matches are ambiguous and must produce a diagnostic rather than a merge or arbitrary choice. Missing mappings and unreadable aliases remain visible limitations.
- A calls `createContentVersion` on the original file bytes. The result is lowercase 64-character SHA-256 hex. Do not hash extracted text or normalize line endings before hashing.
- A creates each excerpt using `createExcerptId`. It hashes a fixed JSON tuple containing schema version, resource ID, content version, view/range, and exact excerpt text. Do not use a retrieval chunk ID or a fresh random ID instead.
- The lead calls `createContextVersion` after anchor registration. It includes the project label, customer/task/period/identifiers, and registered anchor IDs, content versions, view IDs, and selections. Anchor and identifier order do not change this version. Timestamps and search questions do not enter it.
- Location line numbers are one-based, with both endpoints included. `viewId` identifies a deterministic, versioned readable source view, for example `eml:v1`, `kakao:v1`, or `document:v1`. Lines refer to that view, not necessarily raw encoded EML lines. Use LF in readable views and retain exact view text in excerpts; quote validation must not trim or rewrite it.
- Decoded mail headers, MIME attachment names, and body text must have traceable locations in A's readable view. Parser/view changes require a new view ID. A must not silently apply old evidence locations to a different view.

`versions.ts` is the authoritative byte encoding; implementations should call its helpers rather than reimplement hashing. Helpers hash their inputs; callers remain responsible for validating paths, ranges, and required fields.

## A's ports

`ProjectRetrieval` has four methods with optional cancellation signals. Corpus preparation/search methods also receive a workspace-bound repository:

1. `observeResources({ workspacePath, resources })` reads only the known registered sources' current byte hashes and available readable views. It returns present/missing/unreadable observations, without changing registration or indexes. The lead calls it immediately before saving judgments so a source changed during a model call cannot hide behind an unchanged registry.
2. `prepareAnchors` reads input sources, registers their resources with B, and returns anchor references, excerpts, and factual clues. It does not search or classify relations.
3. `collectProjectCandidates` reuses the shared `RetrievalEngine`, registers candidate resources, and returns candidates plus current registered anchor references, anchor excerpts/clues, diagnostics, retrieval count, duration, and truncation status. Default build limits are 10 unique resources and at most one additional search after the initial search. Additional queries must trace to observed clues. Do not read evaluation answers.
4. `searchProject` reads B's snapshot, observes the registered sources' current versions, obtains the resolved scope, and uses existing retrieval. It never discovers new relations or indexes during a query.

`CandidateLimits.maxAdditionalSearches` excludes the initial search. A candidate is a resource with one or more excerpts, rather than an individual retrieval chunk. `Clue.quote` and model references must resolve to an excerpt supplied in the same operation.

Use a separate `source-metadata:v1` excerpt for path/file-name facts; do not prepend metadata to a document/chat content view and shift its line numbers. Its deterministic readable lines include `locator: <registered lexical locator>` and `fileName: <basename>`. It has the same resource ID and raw-byte version as the source. Include this view in current `viewIds` when emitted. Metadata evidence is not a license to search every message of a mixed chat file.

Every new clue sets `origin` to `content`, `metadata`, or `inferred`. A room name read explicitly from chat content is `content`; one guessed from the file name is `inferred` and cites the metadata excerpt. Preserve observed mail header facts with `sender`, `recipient`, `subject`, and `date` kinds instead of forcing them into project-name/task categories. Domain extraction remains a separate `domain` fact. Message-ID, In-Reply-To, and References may use `thread_id` with their original header lines preserved. `file_name` is available for a literal file-name fact.

## Model output and evidence

`RelationJudge` accepts `JudgeInput` and returns `JudgeBatch`. Model output supplies only resource ID, one of the four relations, finite confidence in `[0, 1]`, and excerpt ID/quote references. The lead adds timestamps, model metadata, content/context versions, and validation results. Never accept model-supplied validation success as trusted data.

`modelConfidence` is model-reported confidence, not calibrated accuracy. Quote existence is not evidence that the relation is correct.

For `member`, `shared_reference`, and `other_project`, a valid decision requires nonempty, nonempty-quote evidence resolving to the input, including evidence from the candidate itself. Each reference must match its actual resource, current operation version, and readable view. `insufficient_evidence` may have no citations and `validationStatus: "not_applicable"`. All supplied citations must still be checked. Invalid references remain diagnostic evidence with `status: "invalid"`; they do not qualify a decision for automatic inclusion.

Malformed model output, duplicate/unknown resource IDs, missing candidate decisions, provider failures, and cancellation are errors/diagnostics, not synthetic `insufficient_evidence` answers. Preserve underlying error messages and available usage. An adapter must not invent successful decisions after a failed call. Synthetic adapters are allowed in tests and must be labeled as such.

## B's ports and storage rules

`RelationsRepository` is workspace-bound:

- `registerResource(input)` returns the stable resource record.
- `listResources()` returns workspace-wide registered resource metadata for identity lookup; it does not read corpus contents or perform canonical-path merging.
- `saveProject(project)` stores a registered project; the lead creates project UUIDs.
- `listProjects()` returns stored definitions.
- `readProjectSnapshot(projectId)` returns the project and its associated resources, automatic decisions, and overrides. Missing projects are errors. Include referenced anchor resources so callers can verify current context.
- `saveAutoDecisions({ projectId, contextVersion, decisions })` atomically upserts the provided automatic decisions and returns `savedCount`. Reject an entire batch if project/resource references or current registered versions do not match. Do not delete decisions merely absent from a new candidate batch. Never modify overrides.
- `setOverride({ projectId, resourceId, state })` changes only that pair's user choice and returns its effective override record. `auto` removes the explicit choice; an absent choice has effective state `auto`.
- `resolveProjectScope({ projectId, contextVersion, contextVerified, observations })` computes membership and freshness from current observations. It does not read files, search, or call a model. `contextVerified: false` never enables automatic inclusion; manual choices still remain effective.

For a single JSON state file, acquire the existing file lock before reading and validating the state used for an update. Write a temporary file in the same directory, assert ownership immediately before atomic replacement, and release the lock in `finally`. Do not hold a lock while querying or calling a model. Reuse `src/filesystem/file-lock.ts` without editing it. No new runtime dependency is needed.

| Condition | Scope behavior |
| --- | --- |
| User `exclude` | Excluded regardless of model output |
| User `include` | Included by user choice; preserve the original automatic relation and report freshness |
| `auto` + current, valid `member`/`shared_reference` | Included automatically |
| `auto` + other/insufficient/invalid/stale/unverified/missing | Not included automatically |

Observations distinguish present, missing, and unreadable resources. Present observations include the currently available versioned `viewIds`; matching raw bytes alone does not prove a stored readable view is still valid. An unobserved resource or an empty view list is not assumed current. A stale evidence view must not be returned as permitted evidence.

The supplied `contextVersion` is the current observed context computed by the lead/A, not a copy of the stored value. If it differs from the stored project or a decision, automatic relations are stale, while overrides remain effective. B also checks that all stored anchor versions and views match current observations; an unobserved anchor makes automatic scope unverified, and a changed anchor invalidates it even if a caller supplied the old context hash. A difference in versions is normal stale-state handling, not an error that prevents manual choices from being returned. File moves/copies have no automatic identity or correction inheritance.

Ownership is explicit: the lead owns `observeProjectContext` and the context hashing algorithm in `versions.ts`; A calls that helper during `searchProject` after observing the snapshot's anchors. Build/create services call the same shared version functions. When an anchor cannot be observed or its selected view no longer exists, the helper returns `contextVerified: false` and diagnostics. Its fallback hash is not proof of freshness. B receives the helper result and independently enforces anchor observations and override precedence.

`ScopeEntry.permittedEvidence` contains only current valid evidence for that entry's resource, never evidence from another resource or obsolete bytes. A manually included changed resource remains included but gets no obsolete permitted evidence. Search may not cite old text as current.

For mixed-project chat files, resource-level inclusion is not sufficient proof that every message belongs to the project. A must preserve matching view/ranges. `ProjectSearchItem.scopeApplied` states whether excerpt or resource scope was applied. If only resource filtering is available, return a limitation diagnostic and do not claim unrelated messages were excluded. This message-range limitation is separate from search-target completeness.

`scopeComplete` describes whether the entire known saved project scope was applied as the search target before global ranking/truncation. Current MinSync performs bounded global retrieval followed by filtering, so query results must set it to false with a limitation diagnostic. False does not mean returned items are necessarily wrong; it means relevant saved members may have been omitted before filtering. `scopeApplied` separately describes resource versus excerpt restriction. A queryless stored-scope preview is not retrieval and may report true when the complete stored scope was considered. None of these fields guarantees that all project materials have been discovered.

## Service and JSON results

The lead's workflow connects A candidate collection to the model, validates references, then saves only automatic records through B. Before judging a changed anchor context, it uses `CandidateBatch.anchors` to update the registered project's context with `saveProject`. Recheck relevant observations before saving; reject stale writes rather than attaching new decisions to old input bytes. `rejudge` requests fresh model evaluation of collected candidates; it does not bypass overrides or start indexing.

Services return `OperationResult<T>`: `data`, `diagnostics`, and `stats`. The CLI wraps success as `RelationsSuccess<T>` with `ok: true`, `schemaVersion: 1`, and one command identifier from `RelationsCommand`. Use camelCase keys. Absent optional usage means unknown/not supplied, not zero tokens. Counts and durations in fixtures are synthetic, not measured results.

`service.ts` exports `createRelationsServices(deps: RelationsServiceDependencies)`, keeping CLI configuration outside the domain. `src/cli/relations-runtime.ts` exports `createConfiguredRelationsServices(config: CliConfig, bindings: RelationsRuntimeBindings)`. The CLI resolves read-only configuration once, normalizes the workspace to an absolute path, and supplies A/B implementations through bindings. Until their modules are available, tests may supply fakes but the default CLI is not considered wired. Do not create dynamic missing-module imports or advertise a working default loader.

The Qwen adapter reads `QWEN_API_KEY`, `QWEN_BASE_URL`, optional `QWEN_MODEL` (default `qwen3.8-flash`), and explicit `AUTORAG_RELATIONS_ALLOW_REMOTE=1` only when judging. It uses the compatible chat-completions endpoint without a new SDK dependency. No team-specific endpoint or credential is committed. Non-build commands do not resolve this Qwen judge's credential; the existing retrieval engine retains its own configured requirements. Local model settings and global Jev are unchanged.

The current workflow deliberately rejudges collected candidates; it does not claim safe cross-run judgment caching. With old decisions and `rejudge: false`, it reports `relations-cache-bypassed`. A normal project query reuses saved relations without judging. `invalidEvidenceCount` counts individual invalid citation references; a decision with no candidate-owned evidence can be invalid with zero invalid references, and its diagnostics explain that distinction.

Keep existing error output compatible: `{ "ok": false, "error": "original message" }` on stderr. Invalid CLI arguments exit 2; propagated operational errors exit 1. Successful operations exit 0. Do not emit progress prose on JSON stdout. Core exceptions remain exceptions and are rendered at the CLI boundary.

Type-checked synthetic examples live in `test/project-relations/contract-examples.ts`. They cover all four relations, invalid citation, user exclusion, changed content with a retained include, success JSON, and a provider error. The example locators are illustrative; this file is not a real dataset or a live model test. B owns the separate 18-question evaluation corpus and ground truth.

For an explicitly approved live adapter smoke test, set the credential in the shell environment, configure `QWEN_BASE_URL`, set `AUTORAG_RELATIONS_ALLOW_REMOTE=1`, and run `bun scripts/project-relations/smoke.ts`. It sends only the fixed synthetic contract fixture and checks its four expected relations plus citation validity. It does not test source ingestion, candidate recall, real persistence, CLI wiring, or general accuracy. Never place a key in source, an environment file, argv, or captured output.

## Verification and handoff

This contract commit does not implement storage, extraction, model calls, CLI handlers, or a complete feature. Do not describe type checking or fake examples as live Qwen validation. Keep existing rule/policy files, dependency manifests, lockfile, and generated outputs unchanged. Before the upstream feature PR, obtain the required issue/approach agreement, run integration checks and required live QA, and report existing baseline failures and unexecuted checks explicitly.
