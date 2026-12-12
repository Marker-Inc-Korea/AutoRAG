# Markdown submission checking

Register an official Markdown template with its submission in the same configured search roots. Mark mandatory lines in the template as `Name (required):` or `팀장 성명 (필수):`. A submission may keep or omit the marker. Use one label and value per line. Start sample sections with Markdown headings such as `## 작성 예시` or `## Example`. A sibling heading starts the next section. Optional fields and fenced examples are ignored. Table forms are unsupported.

```sh
autorag form register official.md submission.md
autorag refresh --method parsed
autorag form check submission.md --json
```

The parsed refresh saves a per-submission report under the workspace's `.autorag/forms/`. A blank field points to the line in the submission; a missing field points to the template. Duplicate field labels and pending values need review. Checking uses the latest saved report and checks both source file versions. Refresh again after editing either file. Exit code 0 means all tracked requirements are filled, 3 means at least one finding needs attention, and 1 means no usable report is available. The counts concern explicitly marked fields only. The tool does not validate whether an entered value is factually correct.
