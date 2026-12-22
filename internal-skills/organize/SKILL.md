---
name: organize
description: Rules for acting on files and folders on disk — sort, move, copy, bulk-rename, rename by content, convert formats, create folder structures, or move to the trash. Inspect first, never permanently delete, and confirm the result with a listing.
license: Apache-2.0
---

# Organizing files and folders

The deliverable is the change on disk, not information retrieved from documents.

## Objective & Safety

- Inspect the target location first (read a file only when its content decides the new name or destination). Ask the user if the target folder is ambiguous.
- Follow Local File Safety: never permanently delete; move removed items to the OS trash instead.
- Use `convert_files` / `list_file_conversions` for format conversion, `scan_duplicate_documents` for duplicate checks, and file-name search tools when locating files by name.
- Verify the resulting directory after making changes, and report what you did in plain everyday office words alongside anything skipped or needing user input (never mention shell commands, scripts, or internal tools unless asked).
