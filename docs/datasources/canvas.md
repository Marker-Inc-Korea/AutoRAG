---
title: "Canvas LMS"
description: "Find your unsubmitted online assignments, search lecture file contents, and compare cited grading rules in selected Canvas courses."
---

# Canvas LMS

Connect one student account per private workspace. AutoRAG discovers active student enrollments, follows every course-list page, and checks current membership on each search. Advanced configurations can optionally restrict the connection to explicit course IDs. Enable a personal access token only if your institution permits it. Use your school's Canvas HTTPS origin. HTTP loopback is supported for fixtures.

```json
{
  "datasources": {
    "canvas": {
      "connector": {
        "baseUrl": "https://school.instructure.com",
        "tokenEnv": "CANVAS_TOKEN"
      }
    }
  }
}
```

## Connect on Windows

Open **scripts/windows/Connect-Canvas.cmd** in File Explorer. Enter the school's Canvas origin and your personal access token in the masked field, select Codex or Claude Code, and click **계정 연결**. To locate submission candidates, optionally choose a local documents folder in the same dialog. After the connection reports the course count, open a new chat in the selected app. Enrollment discovery, document parsing, MinSync setup and MCP registration run locally. Node 24+, Bun and the chosen host CLI must be installed on the development machine.

After a failed initial material refresh, reopen the same school and click **계정 연결** to retry with the saved credential. Enter a new token to replace it. Windows protects the saved token with CurrentUser DPAPI under local application data. The host starts a read-only MCP server that decrypts it in the user's session. When the index is older than four hours, opening the host starts a local background refresh. Course materials and excerpts stay in the private workspace until requested by the chat host. The local verification utility can record coverage counts independently of the full private responses.

## Ask a question

- **이번 주에 아직 안 낸 과제 뭐 있어?** The `weekly` query reads each selected course's paginated online assignments with the current student's submission and overridden dates. The week starts Monday at midnight in Seoul. The report contains the query instant, each remaining deadline, requirements and assignment URL, plus separate overdue, undated and uncertain cases. Native Canvas quizzes and graded discussions are included. Unverified external-tool submissions are reported for manual confirmation. `complete` and `checked` describe coverage independent of `topK`.
- **다음 주 과제**, **이번주랑 다음주 과제**, and **아직 안 낸 과제 총 뭐뭐있어?** select `next_week`, `this_and_next_week`, and `all_pending`. Each reads the current student's Canvas submission live. All pending includes confirmed overdue and undated online assignments. A partial course or unverified submission is reported explicitly.
- **그 과제에서 쓰는 B+ 트리 삽입을 설명한 강의자료 찾아줘.** Search with the topic words. Use a scope such as `/canvas/default/courses/101/**` to narrow to the previous assignment's course. Refresh reads course files, module file items, published module pages and linked syllabus or announcement files. Policy attachments can also use locally supported Word, Hangul, spreadsheet and text formats. PDF and PPTX parsing uses the default local parser registry. A hit supplies the course, file name, a passage, the stable Canvas URL and a page or slide when available. The per-file download limit is 32 MiB. The built-in parser runs in a worker with a two-minute per-file deadline. A failing file is reported while the refresh continues with the next file.
- **이번 학기 과목별로 출석이 들어가? 중간·기말 비율도 비교해줘.** The `grading` query returns course-specific evidence from the last refresh, including dated announcements, attachments, syllabi and enabled assignment-group weights. The response carries evidence for each detected percentage, competing sources, absence conditions, and null for unknown or conflicting values. Cite the attachment and its parent announcement for revisions. Review the quoted wording for grading schemes outside the supported Korean and English expressions.

On schools using LearningX, a locally installed Chromium browser can also read published **Weekly Learning** document viewers and PDF/PPTX attachments on a **Board** course-materials board. The connector uses the enrolled student's official Canvas external-tool launch in a temporary browser context. It reads the visible library and follows its pagination. Weekly sources cite the module item, and Board sources cite the Canvas file and parent post. The Canvas API uses GET requests. The browser also permits the tool's normal sign-in form POST during launch. Individual courses or files that fail are listed with their scope. Weekly data is live. The material and policy results include the last refresh time. Opening a host with a stale index starts an automatic refresh. Rotating the token or changing the course selection also selects a fresh local cache. Use an isolated workspace for each account. Search for the assignment title under the corresponding local course folder using `autorag.search.files`. Inspect the candidate before opening the Canvas assignment URL for manual submission.

## Reproduce the fixture

From the checkout, ensure a supported MinSync binary (0.7.9 or newer) is on PATH. The following uses the repository installer with its release verification if MinSync is missing. The fixture initializes a new index and a real AutoRAG stdio subprocess, checks tool discovery, calls each query, and opens the expected source URLs. PDF and PPTX fixtures are synthetic.

```powershell
$env:Path = "$env:USERPROFILE\.bun\bin;$env:Path"
bun install --frozen-lockfile
$env:CANVAS_QA_BIN_ROOT = Join-Path $env:LOCALAPPDATA 'AutoRAG-Canvas-Tools'
node --input-type=module -e "import {ensureMinSyncBinary} from './src/minsync/installer.ts'; await ensureMinSyncBinary({root:process.env.CANVAS_QA_BIN_ROOT})"
$env:Path = "$env:CANVAS_QA_BIN_ROOT\.autorag\bin;$env:Path"
node scripts/manual-qa/run-qa-canvas.mjs --port=43127
node scripts/manual-qa/run-qa-canvas-learningx.mjs
```

On Windows, **scripts/windows/Record-CanvasDemo.cmd** runs the three questions through an ephemeral Codex CLI session using only the synthetic Canvas server. The terminal shows the MCP calls and answer. Keep it open while following the links.

Add `--serve` to keep the synthetic Canvas pages available and print an isolated Codex launch command. The fixture clock is December 10, 2026 at 14:00 KST. Product queries use the current time. See [the MCP server](../agents/mcp-server.md) for the stdio tool contract.
