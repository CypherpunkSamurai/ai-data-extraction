# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

> Initial changelog entry covering the extractor consolidation series.
> No tagged releases exist yet, so all changes to date are listed here.

### Added

- `extract_kilocode.py`: extracts Kilo Code CLI sessions from SQLite
  (`kilo.db`, including `kilo_board` objectives) and IDE-extension tasks from
  `kilocode.kilo-code/tasks/*/api_conversation_history.json`. Preserves
  reasoning, tool calls/results, `has_result` flags and workspace metadata;
  MCP settings keep only `env_keys` instead of secret environment values.
- `extract_sharechat_chatgpt.py`: fetches a ChatGPT shared link and parses
  legacy `serverResponse` JSON, `__NEXT_DATA__` or React Flight payloads.
  Writes JSON and Markdown beside the output, with optional `curl_cffi` for
  browser-like TLS. Network-dependent, so it is not part of `extract_all.sh`.
- `extraction_helpers.py`: shared lossless decoding (BOM sniffing, UTF-8
  first, WHATWG replacement, lone-surrogate sanitization), unicode-safe JSON
  writing, safe chat-ID derivation (including Windows reserved names), and the
  common export layout with `--export_dir` support.
- Companion `.metadata.json` files per chat and a `db_metadata.json` file per
  run whenever an extractor reads additional database/workspace metadata.
- Tests: `tests/test_extraction_helpers.py` and
  `tests/test_ported_extractors.py` cover the shared helpers and the ported
  Claude Code, Codex, Cursor, Cursor CLI, Gemini, OpenCode, Trae, Windsurf,
  Continue, Pi, OMP, Droid, Antigravity, Kilo Code and ChatGPT-share paths.
- README documentation for Antigravity, Cline, Freebuff, Qwen Code and
  ChatGPT shared-link extractors.

### Changed

- Every extractor now writes the same native format: one conversation object
  per `<chat_id>.json` under `export/<agent_id>/<YYYY-MM-DD_HH-MM-SS>/chats/`,
  replacing the old timestamped JSONL files in `extracted_data/`. The output
  root is configurable with `--export_dir DIR`.
- Claude Code: preserves system/init messages, reasoning, tool results,
  custom titles, subagent sessions and metadata, and system events.
- Codex: discovers CLI and Desktop stores, the `sessions/` and
  `archived_sessions/` folders and the `state_*.sqlite` thread index; parses
  `event_msg`, Responses-API `response_item` and `turn_context` records;
  keeps reasoning, user reviews, developer instructions, custom tool calls
  and thread metadata.
- Cursor: per-bubble model/thinking fields, system bubbles, code-context
  selections, workspace JSON metadata and database metadata records.
- Gemini CLI: reads newer JSONL sessions with `$set` updates in addition to
  legacy JSON, keeps tool calls and deduplicates by session ID.
- OpenCode: adds Windows `%APPDATA%` roots and `opencode-local.db`, plus
  `--events`/`--raw-parts` flags, part metadata, session diffs, `has_result`
  interruption flags and a SQLite database metadata sidecar.
- Pi/OMP: a shared parser preserves non-text content blocks, subagent links,
  parent/child sessions and non-active branch entries; OMP also discovers the
  `kimchi` and `veyyon` forks and supports `--prompt-history` snapshots.
- `extract_all.sh`: runs the consolidated extractors, counts per-chat JSON
  files (ignoring metadata sidecars) and reports each output directory.
- `.gitignore`: ignore the generated `export/` directory.

### Fixed

- Chat IDs unsafe as filenames (URI characters, path separators, Windows
  reserved names) are sanitized before writing exports.
- BOM-prefixed, non-UTF-8 and surrogate-containing session files are decoded
  and written without loss or `UnicodeEncodeError`.
- Interrupted tool calls are flagged `has_result: false` instead of being
  silently dropped, and unknown/custom content blocks are preserved.
- Antigravity no longer truncates tool arguments at 500 characters and
  prefers `rawOutput` over `truncatedOutput` for command results.
