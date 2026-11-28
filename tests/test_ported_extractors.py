import contextlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_antigravity
import extract_claude_code
import extract_cline
import extract_codex
import extract_continue
import extract_cursor
import extract_cursor_cli
import extract_deepseekharness
import extract_gemini
import extract_kilocode
import extract_omp
import extract_opencode
import extract_pi
import extract_qwen
import extract_sharechat_chatgpt
import extract_trae
import extract_windsurf
from extraction_helpers import (
    build_chat_metadata,
    default_export_dir,
    format_readable_time,
    parse_export_dir_arg,
    resolve_export_dir,
    safe_chat_id,
    write_chat_exports,
    write_conversations,
    write_db_metadata,
)


class ExtractionHelpersTests(unittest.TestCase):
    def test_default_export_dir_and_export_dir_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with patch("pathlib.Path.cwd", return_value=cwd):
                self.assertEqual(default_export_dir("cursor"), cwd / "export" / "cursor")
                self.assertEqual(resolve_export_dir("cursor"), cwd / "export" / "cursor")
                self.assertEqual(resolve_export_dir("cursor", str(cwd / "custom")), cwd / "custom")
                self.assertEqual(parse_export_dir_arg("codex", []), cwd / "export" / "codex")
                self.assertEqual(parse_export_dir_arg("codex", ["--export_dir", str(cwd / "out")]), cwd / "out")
                out = write_conversations([{"messages": [{"role": "user", "content": "hi"}]}], "gemini")
                self.assertEqual(out.parent, cwd / "export" / "gemini")

    def test_write_conversations_escapes_line_seps_and_writes_db_metadata(self):
        convs = [{"messages": [{"role": "user", "content": "hi\u2028there你好"}]}]
        with tempfile.TemporaryDirectory() as tmp:
            out = write_conversations(convs, "cursor", base_dir=tmp)
            raw = out.read_text(encoding="utf-8")
            self.assertEqual(len(raw.splitlines()), 1)
            self.assertIn("\\u2028", raw)
            self.assertIn("你好", raw)
            self.assertEqual(json.loads(raw)["messages"][0]["content"], "hi\u2028there你好")

            meta_path = write_db_metadata(out, {"source": "cursor", "databases": [{"k": 1}]})
            self.assertEqual(meta_path, out.with_suffix(".metadata.json"))
            self.assertTrue(meta_path.exists())
            self.assertEqual(json.loads(meta_path.read_text(encoding="utf-8"))["source"], "cursor")

    def test_write_chat_exports_layout_and_metadata(self):
        convs = [
            {
                "session_id": "ses:1/a",
                "source": "codex",
                "title": "Hello你好",
                "model": "gpt-5",
                "messages": [{"role": "user", "content": "hi\u2028there"}],
            },
            {
                "session_id": "ses:1/a",
                "source": "codex",
                "messages": [{"role": "assistant", "content": "dup id"}],
            },
            {
                "session_id": "CON",
                "source": "codex",
                "messages": [{"role": "user", "content": "reserved name"}],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with patch("pathlib.Path.cwd", return_value=cwd):
                run_dir, chats_dir, written = write_chat_exports(
                    convs,
                    "codex",
                    db_metadata={"source": "codex", "databases": [{"db_path": "state.sqlite"}]},
                    readable_time="2026-11-28_10-30-00",
                )
            self.assertEqual(run_dir, cwd / "export" / "codex" / "2026-11-28_10-30-00")
            self.assertEqual(chats_dir, run_dir / "chats")
            self.assertEqual([cid for cid, _, _ in written], ["ses_1_a", "ses_1_a_2", "chat_CON"])
            chat0 = json.loads((chats_dir / "ses_1_a.json").read_text(encoding="utf-8"))
            meta0 = json.loads((chats_dir / "ses_1_a.metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(chat0["messages"][0]["content"], "hi\u2028there")
            self.assertNotIn("messages", meta0)
            self.assertEqual(meta0["chat_id"], "ses_1_a")
            self.assertEqual(meta0["title"], "Hello你好")
            self.assertEqual(meta0["message_count"], 1)
            self.assertTrue((run_dir / "db_metadata.json").exists())
            self.assertEqual(safe_chat_id({}, index=4), "chat_00005")
            self.assertNotIn(":", format_readable_time())


class ClaudeCodeExtractorTests(unittest.TestCase):
    def test_extracts_thinking_tool_results_and_utf8_cjk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "projects" / "demo"
            proj.mkdir(parents=True)
            session = proj / "sess1.jsonl"
            rows = [
                {
                    "type": "assistant",
                    "timestamp": "2026-01-01T00:00:00Z",
                    "message": {
                        "model": "claude-opus-4",
                        "content": [
                            {"type": "thinking", "thinking": "Check files"},
                            {"type": "text", "text": "Running tool"},
                            {"type": "tool_use", "id": "tu_1", "name": "read", "input": {"p": "a.py"}},
                        ],
                    },
                },
                {
                    "type": "user",
                    "cwd": "/repo",
                    "timestamp": "2026-01-01T00:00:01Z",
                    "toolUseResult": {"bytes": 4},
                    "message": {
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok你好", "is_error": False},
                        ]
                    },
                },
            ]
            session.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

            convs = extract_claude_code.extract_claude_project_conversations(root)
            self.assertEqual(len(convs), 1)
            msgs = convs[0]["messages"]
            self.assertEqual(len(msgs), 1)
            self.assertEqual(msgs[0]["thinking"], "Check files")
            self.assertEqual(msgs[0]["reasoning"], "Check files")
            self.assertEqual(msgs[0]["tool_results"][0]["name"], "read")
            self.assertEqual(msgs[0]["tool_results"][0]["content"], "ok你好")
            self.assertEqual(msgs[0]["tool_results"][0]["toolUseResult"], {"bytes": 4})


class GeminiExtractorTests(unittest.TestCase):
    def test_extracts_jsonl_with_set_toolcalls_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_jsonl = Path(tmp) / "session-1.jsonl"
            lines = [
                {"sessionId": "g-1", "projectHash": "ph", "startTime": "t0", "lastUpdated": "t1"},
                {"id": "m1", "type": "user", "timestamp": "t0", "content": [{"text": "hello"}]},
                {"id": "m2", "type": "gemini", "timestamp": "t1", "model": "gemini-3",
                 "content": [{"text": "hi"}], "toolCalls": [{"name": "ls", "args": {}}]},
                {"id": "m3", "type": "info", "content": "Notice"},
                {"$set": {"messages": [
                    {"id": "m2", "type": "gemini", "timestamp": "t1", "model": "gemini-3",
                     "content": [{"text": "hi updated"}], "toolCalls": [{"name": "ls", "args": {}}]}
                ]}},
            ]
            file_jsonl.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
            conv = extract_gemini.extract_gemini_session(file_jsonl)
            self.assertEqual(conv["session_id"], "g-1")
            self.assertEqual(conv["session_format"], "jsonl")
            self.assertEqual(conv["messages"][1]["content"], "hi updated")
            self.assertEqual(conv["messages"][1]["tool_calls"][0]["name"], "ls")
            self.assertEqual(len(conv["session_level_lines"]), 1)


class CodexExtractorTests(unittest.TestCase):
    def test_extracts_response_items_and_sqlite_thread_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout = root / "rollout-1.jsonl"
            rows = [
                {"type": "session_meta", "timestamp": "t0", "payload": {"id": "c-1", "cwd": "/proj"}},
                {"type": "response_item", "timestamp": "t1", "payload": {
                    "type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": "fix bug"}],
                }},
                {"type": "response_item", "timestamp": "t2", "payload": {
                    "type": "reasoning", "summary": [{"text": "inspecting"}],
                }},
                {"type": "response_item", "timestamp": "t3", "payload": {
                    "type": "function_call", "name": "bash", "arguments": "{\"cmd\":\"ls\"}", "call_id": "call-1",
                }},
                {"type": "response_item", "timestamp": "t4", "payload": {
                    "type": "function_call_output", "name": "bash", "call_id": "call-1", "output": "a.py",
                }},
                {"type": "response_item", "timestamp": "t5", "payload": {
                    "type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }},
            ]
            rollout.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

            db_path = root / "state_5.sqlite"
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute("CREATE TABLE threads (id TEXT, rollout_path TEXT, title TEXT, git_branch TEXT)")
                conn.execute("INSERT INTO threads VALUES (?, ?, ?, ?)", ("c-1", str(rollout), "My Thread", "main"))
                conn.commit()

            db_records = []
            sessions = extract_codex.find_all_codex_sessions(root, db_records=db_records)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(len(db_records), 1)
            conv = extract_codex.extract_codex_session(sessions[0][0], sessions[0][1])
            self.assertEqual(conv["title"], "My Thread")
            self.assertEqual(conv["git_branch"], "main")
            self.assertEqual(conv["thread_metadata"]["title"], "My Thread")
            roles = [m["role"] for m in conv["messages"]]
            self.assertEqual(roles, ["user", "tool", "assistant"])
            self.assertEqual(conv["messages"][-1]["thoughts"], ["inspecting"])
            self.assertEqual(conv["messages"][-1]["tool_calls"][0]["call_id"], "call-1")


class OpenCodeAndDbMetadataTests(unittest.TestCase):
    def test_opencode_sqlite_preserves_project_events_parts_and_db_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "opencode.db"
            sidecar_dir = root / "storage" / "session_diff"
            sidecar_dir.mkdir(parents=True)
            (sidecar_dir / "ses_1.json").write_text(json.dumps({"diff": "+a"}), encoding="utf-8")

            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE project (id TEXT, worktree TEXT, name TEXT)")
                conn.execute("INSERT INTO project VALUES ('p1', '/w', 'proj')")
                conn.execute(
                    "CREATE TABLE session (id TEXT, title TEXT, directory TEXT, parent_id TEXT, "
                    "project_id TEXT, version TEXT, time_created INTEGER, time_updated INTEGER, "
                    "slug TEXT, permission TEXT)"
                )
                conn.execute(
                    "INSERT INTO session VALUES ('ses_1', 'Title', '/w', NULL, 'p1', '1.2', 1, 2, 'sl', '{\"ask\":true}')"
                )
                conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
                conn.execute(
                    "INSERT INTO message VALUES ('m1', 'ses_1', 1, ?)",
                    (json.dumps({"id": "m1", "sessionID": "ses_1", "role": "assistant", "modelID": "m", "time": {"created": 1}}),),
                )
                conn.execute("CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
                conn.execute(
                    "INSERT INTO part VALUES ('p1', 'm1', 'ses_1', 1, ?)",
                    (json.dumps({"id": "p1", "type": "tool", "tool": "bash", "callID": "c1", "state": {"status": "pending", "input": {"cmd": "x"}}}),),
                )
                conn.execute("CREATE TABLE event (type TEXT, seq INTEGER, aggregate_id TEXT, data TEXT)")
                conn.execute("INSERT INTO event VALUES ('created', 1, 'ses_1', '{\"ok\":true}')")
                conn.commit()

            out_dir = root / "out"
            with patch.object(extract_opencode, "find_opencode_installations", return_value=[("sqlite", db)]), \
                 patch.object(sys, "argv", ["extract_opencode.py", "--events", "--raw-parts", "--export_dir", str(out_dir)]):
                extract_opencode.main()

            chat_files = [
                p for p in out_dir.glob("*/chats/*.json")
                if not p.name.endswith(".metadata.json")
            ]
            chat_meta_files = list(out_dir.glob("*/chats/*.metadata.json"))
            db_meta_files = list(out_dir.glob("*/db_metadata.json"))
            self.assertEqual(len(chat_files), 1)
            self.assertEqual(len(chat_meta_files), 1)
            self.assertEqual(len(db_meta_files), 1)
            self.assertEqual(chat_files[0].name, "ses_1.json")
            self.assertEqual(chat_meta_files[0].name, "ses_1.metadata.json")
            conv = json.loads(chat_files[0].read_text(encoding="utf-8"))
            self.assertEqual(conv["project"]["name"], "proj")
            self.assertEqual(conv["session_diffs"], {"diff": "+a"})
            self.assertEqual(conv["permission"], {"ask": True})
            self.assertEqual(conv["events"][0]["data"], {"ok": True})
            self.assertEqual(conv["messages"][0]["tool_calls"][0]["has_result"], False)
            chat_meta = json.loads(chat_meta_files[0].read_text(encoding="utf-8"))
            self.assertEqual(chat_meta["chat_id"], "ses_1")
            self.assertEqual(chat_meta["project"]["name"], "proj")
            self.assertNotIn("messages", chat_meta)
            meta = json.loads(db_meta_files[0].read_text(encoding="utf-8"))
            self.assertIn("p1", meta["databases"][0]["projects"])

    def test_cursor_keeps_per_bubble_model_and_writes_db_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state.vscdb"
            (Path(tmp) / "workspace.json").write_text(json.dumps({"folder": "file:///work"}), encoding="utf-8")
            composer = {
                "composerId": "comp1",
                "name": "Chat",
                "modelConfig": {"modelName": "default-model"},
                "conversation": [
                    {"type": 1, "text": "hi"},
                    {"type": 2, "text": "ans", "modelId": "bubble-model", "thinking": "hmm"},
                ],
            }
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE ItemTable (key TEXT, value TEXT)")
                conn.execute(
                    "INSERT INTO ItemTable VALUES ('composer.composerData', ?)",
                    (json.dumps({"allComposers": [composer]}),),
                )
                conn.commit()
            db_records = []
            convs = extract_cursor.extract_workspace_composers(db, "ws1", db_records=db_records)
            self.assertEqual(convs[0]["messages"][1]["model"], "bubble-model")
            self.assertEqual(convs[0]["messages"][1]["thinking"], "hmm")
            self.assertEqual(db_records[0]["workspace"]["folder"], "file:///work")

    def test_cursor_cli_extracts_db_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "store.db"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE blobs (id TEXT, data BLOB)")
                conn.execute("CREATE TABLE meta (value TEXT)")
                conn.execute("INSERT INTO blobs VALUES (?, ?)", ("a" * 64, json.dumps({"role": "user", "content": "hi"}).encode()))
                conn.execute(
                    "INSERT INTO meta VALUES (?)",
                    (json.dumps({"latestRootBlobId": "a" * 64, "agentId": "ag1", "extraFlag": True}).encode().hex(),),
                )
                conn.commit()
            db_records = []
            conv = extract_cursor_cli.extract_store(db, "chat1", db_records=db_records)
            self.assertTrue(conv["store_metadata"]["extraFlag"])
            self.assertEqual(len(db_records), 1)

    def test_cline_sqlite_preserves_session_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "data.db"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE sessions (id TEXT, title TEXT, model TEXT, created_at INTEGER)")
                conn.execute("INSERT INTO sessions VALUES ('s1', 'Fix bug', 'claude', 100)")
                conn.execute("CREATE TABLE messages (session_id TEXT, created_at INTEGER, data TEXT)")
                conn.execute("INSERT INTO messages VALUES ('s1', 101, ?)", (json.dumps({"role": "user", "content": "yo"}),))
                conn.commit()
            db_records = []
            convs = extract_cline.extract_from_sqlite(db, db_records=db_records)
            self.assertEqual(convs[0]["title"], "Fix bug")
            self.assertEqual(convs[0]["model"], "claude")
            self.assertEqual(len(db_records), 1)

    def test_trae_and_windsurf_collect_db_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            trae_db = Path(tmp) / "trae.vscdb"
            with contextlib.closing(sqlite3.connect(trae_db)) as conn:
                conn.execute("CREATE TABLE ItemTable (key TEXT, value TEXT)")
                conn.execute(
                    "INSERT INTO ItemTable VALUES ('agent.chat', ?)",
                    (json.dumps({"messages": [{"role": "user", "content": "hi"}], "sessionTitle": "T"}),),
                )
                conn.commit()
            trae_meta = []
            trae_convs = extract_trae.extract_from_sqlite(trae_db, "trae", db_records=trae_meta)
            self.assertEqual(len(trae_convs), 1)
            self.assertEqual(trae_meta[0]["items"][0]["metadata"]["sessionTitle"], "T")

            ws_db = Path(tmp) / "ws.vscdb"
            with contextlib.closing(sqlite3.connect(ws_db)) as conn:
                conn.execute("CREATE TABLE ItemTable (key TEXT, value TEXT)")
                conn.execute(
                    "INSERT INTO ItemTable VALUES ('cascade.chatdata', ?)",
                    (json.dumps({"tabs": [{"tabId": "t1", "chatTitle": "W", "bubbles": [{"type": "user", "text": "q"}]}]}),),
                )
                conn.commit()
            ws_meta = []
            ws_convs = extract_windsurf.extract_windsurf_chat(ws_db, "w1", db_records=ws_meta)
            self.assertEqual(len(ws_convs), 1)
            self.assertEqual(ws_meta[0]["matched_keys"], ["cascade.chatdata"])


class AntigravitySharechatPiOmpTests(unittest.TestCase):
    def test_antigravity_launch_server_returns_3_tuple_on_missing_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            port, csrf, proc = extract_antigravity.launch_server(
                Path(tmp), ls_binary=Path(tmp) / "nonexistent.exe", verbose=False
            )
            self.assertIsNone(port)
            self.assertIsNone(csrf)
            self.assertIsNone(proc)

    def test_antigravity_thinking_only_planner_response(self):
        msg = extract_antigravity._parse_planner_response(
            {"plannerResponse": {"thinking": "deep thought"}}, include_thinking=True, include_full=True
        )
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["thinking"], "deep thought")

    def test_antigravity_supports_ide_20_and_agy_cli_stores(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            gemini = home / ".gemini"
            cfg_proj = gemini / "config" / "projects"
            cfg_proj.mkdir(parents=True)
            (cfg_proj / "proj1.json").write_text(
                json.dumps({"id": "proj1", "name": "DemoProj"}), encoding="utf-8"
            )

            # Antigravity 2.0 store
            v2_dir = gemini / "antigravity"
            (v2_dir / "conversations").mkdir(parents=True)
            (v2_dir / "conversations" / "v2-conv.pb").write_bytes(b"enc")

            # Antigravity IDE store with brain transcript_full.jsonl
            ide_dir = gemini / "antigravity-ide"
            ide_logs = ide_dir / "brain" / "ide-conv" / ".system_generated" / "logs"
            ide_logs.mkdir(parents=True)
            (ide_logs / "transcript_full.jsonl").write_text(
                "\n".join([
                    json.dumps({"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "hi ide"}),
                    json.dumps({"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "content": "hello", "thinking": "plan"}),
                ]),
                encoding="utf-8",
            )

            # agy CLI store with conversation_summaries.db + FTS + transcript + history.jsonl
            cli_dir = gemini / "antigravity-cli"
            cli_dir.mkdir(parents=True)
            (cli_dir / "jetski_state.pbtxt").write_text("installation_uuid: \"x\"\n", encoding="utf-8")
            (cli_dir / "history.jsonl").write_text(
                json.dumps({"display": "/help", "conversationId": "cli-fts-1"}) + "\n",
                encoding="utf-8",
            )
            csdb = cli_dir / "conversation_summaries.db"
            with contextlib.closing(sqlite3.connect(csdb)) as conn:
                conn.execute(
                    "CREATE TABLE conversation_summaries ("
                    "conversation_id TEXT PRIMARY KEY, title TEXT, preview TEXT, "
                    "step_count INTEGER, last_modified_time TEXT, workspace_uris TEXT, "
                    "project_id TEXT, app_data_dir TEXT, raw_summary BLOB)"
                )
                conn.execute(
                    "INSERT INTO conversation_summaries VALUES "
                    "('v2-conv', 'V2 Title', '', 3, '2026-11-28T00:00:00Z', '[]', 'proj1', 'antigravity', NULL)"
                )
                conn.execute(
                    "INSERT INTO conversation_summaries VALUES "
                    "('cli-fts-1', 'CLI Chat', '', 2, '2026-11-28T00:00:00Z', '[\"file:///repo\"]', 'proj1', 'antigravity-cli', NULL)"
                )
                conn.execute(
                    "CREATE TABLE conversations_fts ("
                    "conversation_id TEXT, chunk_index INTEGER, title TEXT, workspace TEXT, project TEXT, user_body TEXT, agent_body TEXT)"
                )
                conn.execute(
                    "INSERT INTO conversations_fts VALUES "
                    "('cli-fts-1', 0, 'CLI Chat', 'repo', 'DemoProj', 'ask cli', 'reply cli')"
                )
                conn.commit()

            out_dir = home / "out"
            with patch("pathlib.Path.home", return_value=home), \
                 patch.dict("os.environ", {"USERPROFILE": str(home), "LOCALAPPDATA": str(home / "AppData/Local"), "APPDATA": str(home / "AppData/Roaming")}, clear=False), \
                 patch.object(sys, "argv", ["extract_antigravity.py", "--no-ls", "--export_dir", str(out_dir)]):
                extract_antigravity.main()

            chats = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in out_dir.glob("*/chats/*.json") if not p.name.endswith(".metadata.json")}
            self.assertIn("v2-conv", chats)
            self.assertIn("ide-conv", chats)
            self.assertIn("cli-fts-1", chats)
            self.assertEqual(chats["v2-conv"]["surface"], "antigravity_2.0")
            self.assertEqual(chats["v2-conv"]["project"]["name"], "DemoProj")
            self.assertEqual(chats["ide-conv"]["surface"], "antigravity_ide")
            self.assertEqual(chats["ide-conv"]["source_format"], "antigravity-transcript-jsonl")
            self.assertEqual(chats["ide-conv"]["messages"][1]["thinking"], "plan")
            self.assertEqual(chats["cli-fts-1"]["surface"], "agy_cli")
            self.assertEqual(chats["cli-fts-1"]["source_format"], "antigravity-sqlite-fts")
            self.assertEqual([m["content"] for m in chats["cli-fts-1"]["messages"]], ["ask cli", "reply cli"])
            self.assertTrue(list(out_dir.glob("*/db_metadata.json")))

    def test_sharechat_parses_html_to_json_without_html_output(self):
        html = (
            '<html><script>var x = {"serverResponse": {"data": {'
            '"title": "Test Chat", '
            '"linear_conversation": [{"id": "n1"}, {"id": "n2"}], '
            '"mapping": {'
            '"n1": {"id": "n1", "message": {"id": "n1", "author": {"role": "user"}, "content": {"parts": ["hi"]}, "create_time": 1}}, '
            '"n2": {"id": "n2", "message": {"id": "n2", "author": {"role": "assistant"}, "content": {"content_type": "code", "text": "print(1)"}, "create_time": 2}}'
            '}}}};</script></html>'
        )
        ext = extract_sharechat_chatgpt.ChatGPTShareExtractor("https://chatgpt.com/share/abc-123")
        with patch.object(ext, "fetch_html", return_value=html):
            result = ext.extract()
        self.assertEqual(result["title"], "Test Chat")
        self.assertEqual(result["message_count"], 2)
        self.assertEqual(result["messages"][1]["content"], "print(1)")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "share_out"
            with patch.object(extract_sharechat_chatgpt.ChatGPTShareExtractor, "fetch_html", return_value=html), \
                 patch.object(sys, "argv", ["extract_sharechat_chatgpt.py", "https://chatgpt.com/share/abc-123", "--export_dir", str(out_dir)]):
                extract_sharechat_chatgpt.main()
            self.assertTrue(list(out_dir.glob("*/chats/abc-123.json")))
            self.assertTrue(list(out_dir.glob("*/chats/abc-123.metadata.json")))
            self.assertTrue(list(out_dir.glob("*/chats/abc-123.md")))
            self.assertEqual(list(out_dir.rglob("*.html")), [])

    def test_pi_preserves_non_text_tool_blocks_and_subagent_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cwd_dir = root / "proj"
            cwd_dir.mkdir()
            parent = cwd_dir / "2026-09-01_s1.jsonl"
            child_dir = cwd_dir / "2026-09-01_s1"
            child_dir.mkdir()
            child = child_dir / "Researcher.jsonl"

            parent_rows = [
                {"type": "session", "id": "s1", "cwd": "/p", "timestamp": "2026-09-01T00:00:00Z"},
                {"type": "message", "id": "m1", "parentId": None, "timestamp": "2026-09-01T00:00:01Z",
                 "message": {"role": "assistant", "content": [
                     {"type": "toolCall", "id": "tc1", "name": "task", "arguments": {}}
                 ]}},
                {"type": "message", "id": "m2", "parentId": "m1", "timestamp": "2026-09-01T00:00:02Z",
                 "message": {"role": "toolResult", "toolCallId": "tc1", "toolName": "task",
                             "content": [{"type": "image", "data": "abc", "mimeType": "image/png"},
                                         {"type": "text", "text": "job `Researcher` done"}]}},
            ]
            child_rows = [
                {"type": "session", "id": "s1-sub", "cwd": "/p", "timestamp": "2026-09-01T00:00:01Z"},
                {"type": "message", "id": "cm1", "parentId": None, "timestamp": "2026-09-01T00:00:01Z",
                 "message": {"role": "assistant", "content": [{"type": "text", "text": "sub answer"}]}},
            ]
            parent.write_text("\n".join(json.dumps(r) for r in parent_rows), encoding="utf-8")
            child.write_text("\n".join(json.dumps(r) for r in child_rows), encoding="utf-8")

            convs = extract_pi.extract_from_root(root, "pi")
            self.assertEqual(len(convs), 2)
            self.assertIn("content_blocks", convs[0]["messages"][1])
            sub = convs[1]
            self.assertTrue(sub["subagent"])
            self.assertEqual(sub["parent_session"], "s1")
            self.assertEqual(sub["subagent_call_number"], 1)
            self.assertEqual(sub["subagent_call_id"], "tc1")
            self.assertEqual(sub["subagent_name"], "Researcher")

    def test_omp_discovers_kimchi_and_veyyon_forks(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            kimchi = fake_home / ".config" / "kimchi" / "harness" / "sessions"
            veyyon = fake_home / ".veyyon" / "profiles" / "default" / "agent" / "sessions"
            kimchi.mkdir(parents=True)
            veyyon.mkdir(parents=True)
            with patch("pathlib.Path.home", return_value=fake_home), patch.dict("os.environ", {}, clear=True):
                roots = extract_omp.find_omp_roots()
            harnesses = {h for h, _ in roots}
            self.assertEqual(harnesses, {"kimchi", "veyyon"})

    def test_continue_uses_lossless_reads_and_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess_dir = Path(tmp) / ".continue" / "sessions"
            sess_dir.mkdir(parents=True)
            sess_file = sess_dir / "c1.json"
            payload = {
                "sessionId": "c1",
                "title": "Test你好",
                "dateCreated": 12345,
                "history": [
                    {
                        "message": {"role": "assistant", "content": "ok", "model": "gpt-4"},
                        "reasoning": {"text": "think"},
                        "toolCallStates": [{"status": "done", "toolCallId": "tc", "tool": {"function": {"name": "ls"}}, "output": "a"}],
                    }
                ],
            }
            sess_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            with patch("pathlib.Path.home", return_value=Path(tmp)):
                convs = extract_continue.extract_continue_sessions()
            self.assertEqual(len(convs), 1)
            self.assertEqual(convs[0]["title"], "Test你好")
            self.assertEqual(convs[0]["created_at"], 12345)
            self.assertEqual(convs[0]["messages"][0]["model"], "gpt-4")
            self.assertEqual(convs[0]["messages"][0]["tool_results"][0]["tool_call_id"], "tc")


class DeepSeekHarnessAndKiloCodeTests(unittest.TestCase):
    def test_extracts_multiframe_zstd_and_projcache(self):
        import zstandard as zstd
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / ".dsh"
            sdir = root / "sessions" / "--repo--" / "session-ds1"
            sdir.mkdir(parents=True)
            frame1 = json.dumps({
                "type": "session", "version": 4, "id": "session-ds1",
                "createdAt": 1000, "cwd": "/repo", "agentPreset": "standard",
            }) + "\n"
            frame2 = "\n".join([
                json.dumps({"type": "session/title", "seq": 1, "time": 1001, "data": {"title": "DS你好"}}),
                json.dumps({"type": "user/message", "seq": 2, "time": 1002, "data": {"id": "u1", "content": [{"type": "text", "text": "hello"}]}}),
                json.dumps({"type": "assistant/message", "seq": 3, "time": 1003, "data": {"turn": 1, "step": 1, "message": {"id": "a1", "role": "assistant", "source": {"model": "ds-v4", "provider": "dsh"}, "content": [{"type": "reasoning", "text": "think"}, {"type": "text", "text": "done"}, {"type": "tool-call", "id": "c1", "name": "read", "arguments": "{\"path\":\"a\"}"}]}}}),
                json.dumps({"type": "tool/result", "seq": 4, "time": 1004, "data": {"turn": 1, "step": 1, "message": {"toolCallId": "c1", "content": [{"type": "text", "text": "ok"}], "isError": False}}}),
            ]) + "\n"
            cctx = zstd.ZstdCompressor()
            blob = cctx.compress(frame1.encode("utf-8")) + cctx.compress(frame2.encode("utf-8"))
            (sdir / "session.v4.jsonl.zstd").write_bytes(blob)

            stor = root / "storages" / "session_projcache" / "sessions"
            stor.mkdir(parents=True)
            (root / "storages" / "workspace.json").write_text(
                json.dumps({"global": {"archivedSessionIds": ["session-ds1"]}, "tables": {"workspaces": {"w1": {"title": "repo", "path": "/repo", "sessionIds": ["session-ds1"]}}}}),
                encoding="utf-8",
            )
            (stor / "session-ds1.json").write_text(
                json.dumps({"version": 7, "record": {"rows": {"tokenMeasurement": {"ver": 1, "val": {"total": 42}}}}}),
                encoding="utf-8",
            )

            out_dir = Path(tmp) / "out_dsh"
            with patch.object(sys, "argv", ["extract_deepseekharness.py", "--no-auto", "--export_dir", str(out_dir), str(root)]):
                extract_deepseekharness.main()

            chat_file = next(out_dir.glob("*/chats/session-ds1.json"))
            meta_file = next(out_dir.glob("*/chats/session-ds1.metadata.json"))
            conv = json.loads(chat_file.read_text(encoding="utf-8"))
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(conv["title"], "DS你好")
            self.assertTrue(conv["archived"])
            self.assertEqual(conv["workspace"]["title"], "repo")
            self.assertEqual(conv["messages"][1]["reasoning"], "think")
            self.assertEqual(conv["messages"][1]["tool_calls"][0]["has_result"], True)
            self.assertEqual(conv["messages"][1]["tool_results"][0]["output"], "ok")
            self.assertNotIn("messages", meta)
            self.assertEqual(meta["chat_id"], "session-ds1")
            self.assertTrue(list(out_dir.glob("*/db_metadata.json")))

    def test_kilocode_cli_sqlite_and_extension_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "kilo.db"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE project (id TEXT, worktree TEXT, name TEXT)")
                conn.execute("INSERT INTO project VALUES ('p1', '/repo', 'kproj')")
                conn.execute("CREATE TABLE kilo_board (root_session_id TEXT, objective TEXT)")
                conn.execute("INSERT INTO kilo_board VALUES ('ks1', 'ship')")
                conn.execute("CREATE TABLE session (id TEXT, project_id TEXT, directory TEXT, title TEXT, version TEXT, time_created INTEGER, time_updated INTEGER)")
                conn.execute("INSERT INTO session VALUES ('ks1', 'p1', '/repo', 'Kilo你好', '1.0', 10, 20)")
                conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
                conn.execute("INSERT INTO message VALUES ('m1', 'ks1', 11, ?)", (json.dumps({"id": "m1", "sessionID": "ks1", "role": "assistant", "modelID": "glm-5"}),))
                conn.execute("CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
                conn.execute("INSERT INTO part VALUES ('p1', 'm1', 'ks1', 12, ?)", (json.dumps({"id": "p1", "type": "text", "text": "hello kilo"}),))
                conn.commit()

            ext = root / "kilocode.kilo-code"
            tdir = ext / "tasks" / "task-ext-1"
            tdir.mkdir(parents=True)
            (tdir / "api_conversation_history.json").write_text(
                json.dumps([
                    {"role": "user", "content": [{"type": "text", "text": "fix bug"}]},
                    {"role": "assistant", "content": [{"type": "reasoning", "text": "why"}, {"type": "tool_use", "id": "tc1", "name": "edit", "input": {"f": "a.py"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tc1", "content": "updated"}]},
                ]),
                encoding="utf-8",
            )
            (tdir / "task_metadata.json").write_text(json.dumps({"files_in_context": [{"path": "a.py"}]}), encoding="utf-8")

            out_dir = root / "out_kilo"
            with patch.object(sys, "argv", ["extract_kilocode.py", "--no-auto", "--export_dir", str(out_dir), str(db), str(ext)]):
                extract_kilocode.main()

            chats = {
                p.stem: json.loads(p.read_text(encoding="utf-8"))
                for p in out_dir.glob("*/chats/*.json")
                if not p.name.endswith(".metadata.json")
            }
            self.assertIn("ks1", chats)
            self.assertIn("task-ext-1", chats)
            self.assertEqual(chats["ks1"]["kilo_board"]["objective"], "ship")
            self.assertEqual(chats["ks1"]["messages"][0]["content"], "hello kilo")
            self.assertEqual(chats["task-ext-1"]["messages"][1]["reasoning"], "why")
            self.assertEqual(chats["task-ext-1"]["messages"][1]["tool_calls"][0]["has_result"], True)
            self.assertEqual(chats["task-ext-1"]["messages"][1]["tool_results"][0]["content"], "updated")
            self.assertTrue(list(out_dir.glob("*/db_metadata.json")))


class FullSourceContentTests(unittest.TestCase):
    def test_claude_code_preserves_subagents_and_system_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / ".claude"
            proj = root / "projects" / "demo"
            sub_dir = proj / "sess-1" / "subagents"
            sub_dir.mkdir(parents=True)

            main_lines = [
                json.dumps({"type": "system", "subtype": "init", "systemPrompt": "Follow repo rules", "content": "Init system", "uuid": "u0", "timestamp": "2026-01-01T00:00:00Z"}),
                json.dumps({"type": "custom-title", "customTitle": "Main Session"}),
                json.dumps({"type": "user", "cwd": "/repo", "sessionId": "sess-1", "uuid": "u1", "message": {"role": "user", "content": "spawn agent"}, "timestamp": "2026-01-01T00:00:01Z"}),
                json.dumps({"type": "assistant", "uuid": "u2", "parentUuid": "u1", "message": {"role": "assistant", "model": "claude-opus-4-6", "content": [{"type": "tool_use", "id": "tu1", "name": "Task", "input": {"prompt": "inspect", "subagent_type": "Explore"}}]}, "timestamp": "2026-01-01T00:00:02Z"}),
                json.dumps({"type": "user", "uuid": "u3", "parentUuid": "u2", "toolUseResult": {"agentId": "a1"}, "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "done"}]}, "timestamp": "2026-01-01T00:00:03Z"}),
            ]
            (proj / "sess-1.jsonl").write_text("\n".join(main_lines) + "\n", encoding="utf-8")

            sub_lines = [
                json.dumps({"type": "user", "isSidechain": True, "agentId": "a1", "sessionId": "sess-1", "uuid": "su1", "message": {"role": "user", "content": "inspect"}, "timestamp": "2026-01-01T00:00:02Z"}),
                json.dumps({"type": "assistant", "isSidechain": True, "agentId": "a1", "sessionId": "sess-1", "uuid": "su2", "message": {"role": "assistant", "model": "claude-haiku-4-5", "content": [{"type": "text", "text": "found it"}]}, "timestamp": "2026-01-01T00:00:03Z"}),
            ]
            (sub_dir / "agent-a1.jsonl").write_text("\n".join(sub_lines) + "\n", encoding="utf-8")
            (sub_dir / "agent-a1.meta.json").write_text(json.dumps({"agentType": "Explore"}), encoding="utf-8")

            convs = {c["session_id"]: c for c in extract_claude_code.extract_claude_project_conversations(root)}
            self.assertIn("sess-1", convs)
            self.assertIn("agent-a1", convs)
            main_conv = convs["sess-1"]
            self.assertEqual(main_conv["title"], "Main Session")
            self.assertEqual(main_conv["messages"][0]["role"], "system")
            self.assertIn("Follow repo rules", main_conv["messages"][0]["content"])
            self.assertEqual(main_conv["subagent_ids"], ["a1"])
            self.assertEqual(len(main_conv["system_events"]), 1)

            sub_conv = convs["agent-a1"]
            self.assertTrue(sub_conv.get("subagent"))
            self.assertEqual(sub_conv["parent_session_id"], "sess-1")
            self.assertEqual(sub_conv["agent_id"], "a1")
            self.assertEqual(sub_conv["agent_meta"]["agentType"], "Explore")

    def test_codex_preserves_developer_instructions_custom_tools_and_subagent(self):
        with tempfile.TemporaryDirectory() as tmp:
            rf = Path(tmp) / "rollout-1.jsonl"
            lines = [
                json.dumps({
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": "th-sub",
                        "cwd": "/repo",
                        "source": {"subagent": {"thread_spawn": {"parent_thread_id": "th-parent"}}},
                        "forked_from_id": "th-parent",
                        "agent_nickname": "worker",
                        "agent_role": "researcher",
                        "base_instructions": {"text": "Base system instructions"},
                    },
                }),
                json.dumps({
                    "timestamp": "2026-01-01T00:00:01Z",
                    "type": "turn_context",
                    "payload": {"model": "gpt-5.4", "developer_instructions": "Dev instructions"},
                }),
                json.dumps({
                    "timestamp": "2026-01-01T00:00:02Z",
                    "type": "response_item",
                    "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "System prompt text"}]},
                }),
                json.dumps({
                    "timestamp": "2026-01-01T00:00:03Z",
                    "type": "response_item",
                    "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
                }),
                json.dumps({
                    "timestamp": "2026-01-01T00:00:04Z",
                    "type": "response_item",
                    "payload": {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "*** Begin Patch"},
                }),
                json.dumps({
                    "timestamp": "2026-01-01T00:00:05Z",
                    "type": "response_item",
                    "payload": {"type": "custom_tool_call_output", "call_id": "c1", "output": "ok"},
                }),
                json.dumps({
                    "timestamp": "2026-01-01T00:00:06Z",
                    "type": "response_item",
                    "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "patched"}]},
                }),
            ]
            rf.write_text("\n".join(lines) + "\n", encoding="utf-8")

            conv = extract_codex.extract_codex_session(rf)
            self.assertIsNotNone(conv)
            self.assertEqual(conv["base_instructions"], {"text": "Base system instructions"})
            self.assertEqual(conv["developer_instructions"], "Dev instructions")
            self.assertTrue(conv["subagent"])
            self.assertEqual(conv["parent_thread_id"], "th-parent")
            self.assertEqual(conv["forked_from_id"], "th-parent")
            self.assertEqual(conv["messages"][0]["role"], "developer")
            self.assertEqual(conv["messages"][0]["content"], "System prompt text")
            asst_tools = [m for m in conv["messages"] if m.get("tool_calls")]
            self.assertTrue(asst_tools)
            self.assertEqual(asst_tools[0]["tool_calls"][0]["name"], "apply_patch")
            self.assertEqual(conv["tool_results"][0]["output"], "ok")
            tool_msgs = [m for m in conv["messages"] if m.get("role") == "tool"]
            self.assertEqual(tool_msgs[0]["content"], "ok")

    def test_antigravity_preserves_system_and_invoke_subagent_steps(self):
        steps = [
            {
                "type": "CORTEX_STEP_TYPE_SYSTEM_MESSAGE",
                "metadata": {"source": "CORTEX_STEP_SOURCE_SYSTEM"},
                "systemMessage": {"message": "Follow Workspace Rules"},
            },
            {
                "type": "CORTEX_STEP_TYPE_INVOKE_SUBAGENT",
                "metadata": {
                    "generatorModel": "MODEL_PLACEHOLDER_M26",
                    "toolCall": {
                        "id": "sub1",
                        "name": "invoke_subagent",
                        "argumentsJson": json.dumps({"Role": "Researcher", "Prompt": "check files"}),
                    },
                },
                "invokeSubagent": {"conversationId": "child-conv-1", "response": "checked ok"},
            },
            {
                "type": "CORTEX_STEP_TYPE_ERROR_MESSAGE",
                "errorMessage": {"error": {"userErrorMessage": "quota hit"}},
            },
        ]
        full_msgs = extract_antigravity.parse_steps(steps, level=extract_antigravity.FieldLevel.FULL)
        roles = [m["role"] for m in full_msgs]
        self.assertEqual(roles, ["system", "assistant", "tool", "system"])
        self.assertIn("Follow Workspace Rules", full_msgs[0]["content"])
        self.assertEqual(full_msgs[2]["subagent_conversation_id"], "child-conv-1")
        self.assertEqual(full_msgs[2]["subagent_role"], "Researcher")
        self.assertEqual(full_msgs[2]["subagent_prompt"], "check files")
        self.assertEqual(full_msgs[3]["content"], "quota hit")

        basic_msgs = extract_antigravity.parse_steps(steps, level=extract_antigravity.FieldLevel.DEFAULT)
        self.assertFalse(any(m.get("role") == "system" for m in basic_msgs))

    def test_deepseekharness_default_includes_system_and_subagent(self):
        events = [
            {"type": "session", "id": "s-sub", "version": 4, "cwd": "/repo", "delegationDepth": 1, "parentSessionId": "s-root"},
            {"type": "system/message", "seq": 1, "data": {"message": {"content": [{"type": "text", "text": "harness system prompt"}]}}},
            {"type": "developer/message", "seq": 2, "data": {"message": {"content": [{"type": "text", "text": "developer note"}]}}},
            {"type": "user/message", "seq": 3, "data": {"message": {"content": [{"type": "text", "text": "go"}]}}},
            {"type": "assistant/message", "seq": 4, "data": {"message": {"source": {"model": "deepseek-reasoner"}, "content": [{"type": "thinking", "thinking": "step1"}, {"type": "text", "text": "done"}]}}},
        ]
        conv = extract_deepseekharness.parse_dsh_session_events(events)
        self.assertIsNotNone(conv)
        self.assertTrue(conv["subagent"])
        self.assertEqual(conv["parent_session_id"], "s-root")
        roles = [m["role"] for m in conv["messages"]]
        self.assertEqual(roles, ["system", "developer", "user", "assistant"])

    def test_qwen_preserves_system_at_command_and_telemetry_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            jf = Path(tmp) / "q1.jsonl"
            nodes = [
                {"uuid": "1", "sessionId": "q1", "type": "system", "subtype": "at_command", "timestamp": "2026-01-01T00:00:00Z", "message": {"parts": [{"text": "@README.md context"}]}},
                {"uuid": "2", "sessionId": "q1", "type": "system", "subtype": "ui_telemetry", "timestamp": "2026-01-01T00:00:01Z", "systemPayload": {"uiEvent": {"fps": 60}}},
                {"uuid": "3", "sessionId": "q1", "type": "user", "timestamp": "2026-01-01T00:00:02Z", "message": {"parts": [{"text": "hi"}]}},
                {"uuid": "4", "sessionId": "q1", "type": "assistant", "model": "qwen3-coder", "timestamp": "2026-01-01T00:00:03Z", "message": {"parts": [{"text": "hello"}]}},
            ]
            jf.write_text("\n".join(json.dumps(n) for n in nodes) + "\n", encoding="utf-8")
            conv = extract_qwen.extract_project_session(jf)
            self.assertIsNotNone(conv)
            self.assertEqual([m["role"] for m in conv["messages"]], ["system", "user", "assistant"])
            self.assertEqual(conv["messages"][0]["subtype"], "at_command")
            self.assertEqual(len(conv["system_events"]), 2)

    def test_sharechat_preserves_system_messages(self):
        extractor = extract_sharechat_chatgpt.ChatGPTShareExtractor("https://chatgpt.com/share/test")
        raw = {
            "title": "Sys Test",
            "mapping": {
                "0": {"id": "0", "message": {"id": "0", "author": {"role": "system"}, "create_time": 1, "content": {"parts": ["You are helpful"]}}},
                "1": {"id": "1", "message": {"id": "1", "author": {"role": "user"}, "create_time": 2, "content": {"parts": ["Hi"]}}},
                "2": {"id": "2", "message": {"id": "2", "author": {"role": "assistant"}, "create_time": 3, "content": {"parts": ["Hello"]}}},
            },
        }
        _, parsed = extractor.parse_messages(raw)
        self.assertEqual([m.role for m in parsed], ["system", "user", "assistant"])
        self.assertEqual(parsed[0].content, "You are helpful")

    def test_pi_preserves_other_branch_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            sf = Path(tmp) / "pi-branch.jsonl"
            entries = [
                {"type": "session", "id": "pi1"},
                {"type": "message", "id": "e1", "message": {"role": "user", "content": "start"}},
                {"type": "message", "id": "e2", "parentId": "e1", "message": {"role": "assistant", "content": [{"type": "text", "text": "abandoned branch"}]}},
                {"type": "message", "id": "e3", "parentId": "e1", "message": {"role": "assistant", "content": [{"type": "text", "text": "active branch"}]}},
            ]
            sf.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
            conv = extract_pi.extract_session(sf, "pi")
            self.assertIsNotNone(conv)
            self.assertEqual([m["content"] for m in conv["messages"]], ["start", "active branch"])
            self.assertEqual(len(conv["other_branch_entries"]), 1)
            self.assertEqual(conv["other_branch_entries"][0]["id"], "e2")

    def test_cursor_preserves_system_bubbles_and_kilocode_redacts_mcp_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "state.vscdb"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", (
                    "composerData:c1",
                    json.dumps({"composerId": "c1", "fullConversationHeadersOnly": [{"bubbleId": "b0", "type": 3}, {"bubbleId": "b1", "type": 1}, {"bubbleId": "b2", "type": 2}]}),
                ))
                conn.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", ("bubbleId:c1:b0", json.dumps({"type": 3, "text": "System rule", "usageData": {"tokens": 5}})))
                conn.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", ("bubbleId:c1:b1", json.dumps({"type": 1, "text": "User q"})))
                conn.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", ("bubbleId:c1:b2", json.dumps({"type": 2, "text": "AI ans"})))
                conn.commit()
            convs = extract_cursor.extract_global_composers(db)
            self.assertEqual(len(convs), 1)
            self.assertEqual([m["role"] for m in convs[0]["messages"]], ["system", "user", "assistant"])
            self.assertEqual(convs[0]["messages"][0]["usage_data"], {"tokens": 5})

            ext = root / "kilocode.kilo-code"
            sdir = ext / "settings"
            sdir.mkdir(parents=True)
            (sdir / "custom_modes.yaml").write_text("customModes:\n  - slug: architect\n", encoding="utf-8")
            (sdir / "mcp_settings.json").write_text(json.dumps({"mcpServers": {"s1": {"command": "npx", "env": {"API_KEY": "secret-val"}}}}), encoding="utf-8")
            ext_meta = extract_kilocode._extract_extension_metadata(ext)
            self.assertIn("customModes", ext_meta["custom_modes_yaml"])
            s1 = ext_meta["mcp_settings"]["mcpServers"]["s1"]
            self.assertNotIn("env", s1)
            self.assertEqual(s1["env_keys"], ["API_KEY"])

    def test_opencode_freebuff_droid_continue_full_tool_and_subagent_content(self):
        import extract_continue
        import extract_droid
        import extract_freebuff
        import extract_trae
        import extract_windsurf

        # OpenCode: errored tool result, full patch text, and subtask subagent call
        assembled = extract_opencode._assemble_parts([
            {"id": "p1", "type": "tool", "tool": "bash", "callID": "c1", "state": {"status": "error", "input": {"cmd": "bad"}, "error": "boom", "metadata": {"exit": 1}}},
            {"id": "p2", "type": "patch", "text": "--- a\n+++ b\n@@ +1 @@\n+hi"},
            {"id": "p3", "type": "subtask", "agent": "reviewer", "prompt": "review diff", "model": "gpt-5"},
        ])
        self.assertTrue(assembled["tool_calls"][0]["has_result"])
        self.assertEqual(assembled["tool_results"][0]["error"], "boom")
        self.assertIn("@@ +1 @@", assembled["content"])
        self.assertEqual(assembled["subtasks"][0]["agent"], "reviewer")
        self.assertEqual(assembled["tool_calls"][1]["type"], "subtask")

        # Freebuff: nested subagents, tool error, and unknown blocks preserved
        fb = extract_freebuff.assemble_blocks([
            {"type": "tool", "toolCallId": "t1", "toolName": "run", "input": {"a": 1}, "error": "fail"},
            {"type": "agent", "agentId": "ag1", "blocks": [{"type": "agent", "agentId": "ag2", "blocks": [{"type": "text", "content": "nested"}]}]},
            {"type": "custom_widget", "data": 42},
        ], include_raw_blocks=True)
        self.assertTrue(fb["tool_calls"][0]["has_result"])
        self.assertEqual(fb["tool_results"][0]["error"], "fail")
        self.assertEqual(fb["subagents"][0]["subagents"][0]["content"], "nested")
        self.assertEqual(fb["other_blocks"][0]["type"], "custom_widget")

        # Droid: preserves model, usage, tool_result structured content, and unknown items
        d_msg = extract_droid.normalize_droid_message({
            "id": "dm1",
            "message": {
                "role": "assistant",
                "model": "claude-opus-4-6",
                "usage": {"input_tokens": 9},
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu1", "is_error": True, "content": {"exitCode": 2}},
                    {"type": "custom_block", "foo": "bar"},
                ],
            },
        })
        self.assertEqual(d_msg["model"], "claude-opus-4-6")
        self.assertEqual(d_msg["usage"]["input_tokens"], 9)
        self.assertTrue(d_msg["tool_results"][0]["is_error"])
        self.assertIn("exitCode", d_msg["tool_results"][0]["content"])
        self.assertEqual(d_msg["other_items"][0]["foo"], "bar")

        # Antigravity: no 500-char arg truncation and prefers rawOutput
        long_prompt = "X" * 700
        steps = extract_antigravity.parse_steps([
            {"type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE", "plannerResponse": {"response": "calling", "toolCalls": [{"id": "pc1", "name": "fn"}]}},
            {"type": "CORTEX_STEP_TYPE_FIND", "status": "CORTEX_STEP_STATUS_DONE", "find": {"truncatedOutput": "short", "rawOutput": "full raw output"}},
            {"type": "CORTEX_STEP_TYPE_RUN_COMMAND", "status": "CORTEX_STEP_STATUS_CLEARED", "metadata": {"toolCall": {"id": "rc1", "name": "custom", "argumentsJson": json.dumps({"Prompt": long_prompt})}}},
        ])
        self.assertEqual(steps[0]["tool_calls"][0]["id"], "pc1")
        self.assertEqual(steps[1]["content"], "full raw output")
        self.assertEqual(steps[2]["role"], "assistant")
        self.assertEqual(steps[2]["tool_calls"][0]["args"]["Prompt"], long_prompt)
        self.assertEqual(steps[3]["role"], "tool")
        self.assertEqual(steps[3]["content"], long_prompt)

        # Windsurf: preserves system bubbles and tool_calls
        wc = extract_windsurf.extract_agent_conversation({
            "name": "ws-test",
            "conversation": [
                {"type": 3, "role": "system", "text": "sys rule"},
                {"type": 2, "text": "reply", "model": "swe-1", "toolCalls": [{"id": "w1", "name": "read"}], "subagents": [{"id": "sa1"}]},
            ],
        }, "agentData:1")
        self.assertEqual([m["role"] for m in wc["messages"]], ["system", "assistant"])
        self.assertEqual(wc["messages"][1]["tool_calls"][0]["id"], "w1")
        self.assertEqual(wc["messages"][1]["subagents"][0]["id"], "sa1")


if __name__ == "__main__":
    unittest.main()
