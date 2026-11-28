#!/usr/bin/env python3
"""
Extract ALL OpenCode conversation data
Supports: CLI (JSON files & SQLite opencode.db) and Desktop (Tauri .dat files)

Storage locations:
- CLI (all platforms): ~/.local/share/opencode/ (or $XDG_DATA_HOME/opencode, %APPDATA%/opencode)
- Desktop: Platform-specific Tauri app data directories

Features:
- Extracts conversations from SQLite (1.2+), legacy JSON (1.1.x), and Desktop Tauri .dat
- Preserves full message & part fidelity (tokens, cost, reasoning, tool calls + has_result,
  file/patch/snapshot parts, optional raw parts & event log)
- Attaches project metadata from SQLite project table & sidecar storage metadata
- Reconstructs session metadata (directory, title, timestamps) when metadata files are missing
"""

import json
import os
import platform
import re
import sqlite3
import struct
import sys
from collections import defaultdict
from pathlib import Path

from extraction_helpers import (
    decode_bytes_lossless,
    ensure_unicode_stdio,
    make_chats_run_dir,
    read_text_lossless,
    resolve_export_dir,
    write_chat_record,
    write_json_file,
)


def _safe_json_loads(s):
    """Parse a JSON string, returning the raw string on failure."""
    if not isinstance(s, str):
        return s
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return s


def find_opencode_installations():
    """Find all OpenCode installation directories and SQLite databases."""
    system = platform.system()
    home = Path.home()

    locations = []
    seen = set()

    def add_cli_root(cli_dir):
        if not cli_dir.exists():
            return
        if (cli_dir / 'storage' / 'message').exists():
            k = ('cli', cli_dir.resolve().as_posix().lower())
            if k not in seen:
                seen.add(k)
                locations.append(('cli', cli_dir))
        for db_name in ('opencode.db', 'opencode-local.db'):
            db = cli_dir / db_name
            if db.exists() and db.stat().st_size > 0:
                k = ('sqlite', db.resolve().as_posix().lower())
                if k not in seen:
                    seen.add(k)
                    locations.append(('sqlite', db))

    cli_candidates = [home / '.local' / 'share' / 'opencode']
    if system == "Darwin":
        cli_candidates.append(home / "Library/Application Support/opencode")
        if os.environ.get('XDG_DATA_HOME'):
            cli_candidates.insert(0, Path(os.environ['XDG_DATA_HOME']) / 'opencode')
    elif system == "Linux":
        cli_candidates.insert(
            0, Path(os.environ.get('XDG_DATA_HOME', home / '.local/share')) / 'opencode'
        )
    elif system == "Windows":
        cli_candidates.append(
            Path(os.environ.get('APPDATA', home / 'AppData/Roaming')) / 'opencode'
        )

    for cli_dir in cli_candidates:
        add_cli_root(cli_dir)

    if system == "Darwin":
        desktop_dirs = [home / "Library/Application Support/ai.opencode.app"]
    elif system == "Linux":
        desktop_dirs = [
            Path(os.environ.get('XDG_DATA_HOME', home / '.local/share')) / 'ai.opencode.app',
            home / ".local/share/ai.opencode.app",
        ]
    elif system == "Windows":
        desktop_dirs = [
            Path(os.environ.get('APPDATA', home / 'AppData/Roaming')) / 'ai.opencode.app'
        ]
    else:
        desktop_dirs = []

    for desktop_dir in desktop_dirs:
        if desktop_dir.exists():
            k = ('desktop', desktop_dir.resolve().as_posix().lower())
            if k not in seen:
                seen.add(k)
                locations.append(('desktop', desktop_dir))
            for db_name in ('opencode.db', 'opencode-local.db'):
                db_desktop = desktop_dir / db_name
                if db_desktop.exists() and db_desktop.stat().st_size > 0:
                    kd = ('sqlite', db_desktop.resolve().as_posix().lower())
                    if kd not in seen:
                        seen.add(kd)
                        locations.append(('sqlite', db_desktop))

    return locations


def read_tauri_store(dat_file):
    """Parse Tauri store .dat files (length-prefixed key-value pairs)."""
    try:
        with open(dat_file, 'rb') as f:
            data = f.read()

        store = {}
        offset = 0

        while offset < len(data):
            if offset + 4 > len(data):
                break

            key_len = struct.unpack('<I', data[offset:offset + 4])[0]
            offset += 4

            if key_len > 10000 or offset + key_len > len(data):
                break

            key = data[offset:offset + key_len].decode('utf-8', errors='surrogateescape')
            offset += key_len

            if offset + 4 > len(data):
                break

            value_len = struct.unpack('<I', data[offset:offset + 4])[0]
            offset += 4

            if value_len > 1000000 or offset + value_len > len(data):
                break

            try:
                value_bytes = data[offset:offset + value_len]
                value = json.loads(decode_bytes_lossless(value_bytes))
                store[key] = value
            except Exception:
                pass

            offset += value_len

        return store

    except Exception as e:
        print(f"Error reading Tauri store {dat_file}: {e}")
        return {}


def extract_directory_from_content(text):
    """Try to extract a directory path from text content (e.g., tool commands)."""
    if not text:
        return None

    cd_pattern = r'cd\s+(["\']?)([^\s\'"]+)\1'
    for match in re.findall(cd_pattern, text):
        path = match[1] if isinstance(match, tuple) else match
        if path and (path.startswith('/') or path.startswith('~') or path[1:].startswith(':')):
            return path

    cwd_pattern = r'(?:working\s+)?directory[:\s]+(["\']?)([^\s\'"]+)\1'
    for match in re.findall(cwd_pattern, text):
        path = match[1] if isinstance(match, tuple) else match
        if path and (path.startswith('/') or path.startswith('~') or path[1:].startswith(':')):
            return path

    abs_path_pattern = r'(?:^|\s|/)(/[^/\s\'"]{2,})'
    for path in re.findall(abs_path_pattern, text):
        if path and len(path) > 3 and not path.endswith('.') and not path.endswith('..'):
            return path

    return None


def extract_project_id_from_content(text):
    """Try to extract a project ID from text content."""
    if not text:
        return None

    project_pattern = r'(?:project[-_]?id|project)[=:\s]+([a-zA-Z0-9_-]+)'
    match = re.search(project_pattern, text, re.IGNORECASE)
    if match:
        return match.group(1)

    return None


def load_sidecar_json(storage_dir, category, session_id):
    sidecar_file = Path(storage_dir) / 'storage' / category / f'{session_id}.json'
    if not sidecar_file.exists():
        return None
    try:
        return json.loads(read_text_lossless(sidecar_file))
    except Exception:
        return None


def _attach_sidecar_metadata(conversation, storage_dir, session_id):
    for category, field in (
        ('session_diff', 'session_diffs'),
        ('directory-readme', 'directory_readme'),
        ('agent-usage-reminder', 'agent_usage'),
        ('rules-injector', 'rules_injector'),
    ):
        val = load_sidecar_json(storage_dir, category, session_id)
        if val:
            conversation[field] = val


def _extract_message_fields(msg_data):
    """Extract ALL fields from a message data dict."""
    m = {}
    m['id'] = msg_data.get('id')
    m['session_id'] = msg_data.get('sessionID')
    m['role'] = msg_data.get('role')
    m['timestamp'] = (msg_data.get('time') or {}).get('created')
    m['time_completed'] = (msg_data.get('time') or {}).get('completed')
    if 'modelID' in msg_data:
        m['model'] = msg_data['modelID']
    if 'providerID' in msg_data:
        m['provider'] = msg_data['providerID']
    if isinstance(msg_data.get('model'), dict):
        m['model_object'] = msg_data['model']
    if 'agent' in msg_data:
        m['agent'] = msg_data['agent']
    if 'mode' in msg_data:
        m['mode'] = msg_data['mode']
    p = msg_data.get('path') or {}
    if p:
        m['path_cwd'] = p.get('cwd')
        m['path_root'] = p.get('root')
    if 'tokens' in msg_data:
        m['tokens'] = msg_data['tokens']
    if 'cost' in msg_data:
        m['cost'] = msg_data['cost']
    if 'finish' in msg_data:
        m['finish_reason'] = msg_data['finish']
    if 'error' in msg_data:
        m['message_error'] = msg_data['error']
    if 'parentID' in msg_data:
        m['parent_message_id'] = msg_data['parentID']
    if 'summary' in msg_data:
        m['summary'] = msg_data['summary']
    if 'tools' in msg_data:
        m['tools'] = msg_data['tools']
    if 'variant' in msg_data:
        m['variant'] = msg_data['variant']
    if 'system' in msg_data:
        m['system'] = msg_data['system']
    return m


def _extract_part_fields(part_data):
    """Extract ALL fields from a part data dict."""
    p = {}
    p['id'] = part_data.get('id')
    p['type'] = part_data.get('type')
    p['text'] = part_data.get('text', '')
    p['synthetic'] = part_data.get('synthetic')
    p['session_id'] = part_data.get('sessionID')
    p['message_id'] = part_data.get('messageID')
    t = part_data.get('time') or {}
    if t:
        p['time_start'] = t.get('start')
        p['time_end'] = t.get('end')
    if 'metadata' in part_data:
        p['metadata'] = part_data['metadata']
    if part_data.get('type') in ('tool', 'tool-call'):
        p['tool'] = part_data.get('tool')
        p['call_id'] = part_data.get('callID')
        s = part_data.get('state') or {}
        if s:
            p['state_status'] = s.get('status')
            p['state_input'] = s.get('input')
            p['state_output'] = s.get('output')
            p['state_title'] = s.get('title')
            if 'metadata' in s:
                p['state_metadata'] = s['metadata']
            if 'time' in s:
                p['state_time'] = s['time']
            if 'error' in s:
                p['state_error'] = s['error']
            if 'attachments' in s:
                p['state_attachments'] = s['attachments']
            if 'raw' in s:
                p['state_raw'] = s['raw']
    if part_data.get('type') == 'step-finish':
        p['reason'] = part_data.get('reason')
        p['cost'] = part_data.get('cost')
        if 'tokens' in part_data:
            p['tokens'] = part_data['tokens']
    if part_data.get('type') == 'file':
        p['filename'] = part_data.get('filename')
        p['mime'] = part_data.get('mime')
        p['url'] = part_data.get('url')
        if 'source' in part_data:
            p['source'] = part_data['source']
    if 'snapshot' in part_data:
        p['snapshot'] = part_data['snapshot']
    if 'files' in part_data:
        p['files'] = part_data['files']
    if 'hash' in part_data:
        p['hash'] = part_data['hash']
    # Preserve any additional type-specific fields (e.g. subtask prompt/agent/command/model).
    for extra_k, extra_v in part_data.items():
        if extra_k not in ('id', 'type', 'text', 'synthetic', 'sessionID', 'messageID',
                           'time', 'metadata', 'tool', 'callID', 'state', 'reason',
                           'cost', 'tokens', 'filename', 'mime', 'url', 'source',
                           'snapshot', 'files', 'hash') and extra_v is not None:
            p[extra_k] = extra_v
    return p


def _assemble_parts(parts_data_list, raw=False):
    """Assemble parts into content, tool_calls, tool_results, reasoning, subtasks, full parts array."""
    content_parts = []
    tool_calls = []
    tool_results = []
    subtasks = []
    reasoning_parts = []
    parts_out = []
    for pd in parts_data_list:
        if not isinstance(pd, dict):
            continue
        parts_out.append(pd if raw else _extract_part_fields(pd))
        pt = pd.get('type')
        txt = pd.get('text', '')
        if pt == 'text':
            content_parts.append(txt)
        elif pt in ('tool', 'tool-call'):
            s = pd.get('state') or {}
            tn = pd.get('tool', pd.get('name'))
            has_output = ('output' in s and s.get('output') is not None) or ('error' in s and s.get('error') is not None)
            tc = {
                'id': pd.get('callID', pd.get('id')),
                'name': tn,
                'input': s.get('input', pd.get('input')),
                'has_result': has_output,
            }
            if has_output:
                tr = {
                    'tool_call_id': pd.get('callID', pd.get('id')),
                    'tool': tn,
                    'output': s.get('output'),
                }
                if s.get('status'):
                    tr['status'] = s['status']
                if 'error' in s and s['error'] is not None:
                    tr['error'] = s['error']
                    if tr['output'] is None:
                        tr['output'] = s['error']
                if s.get('metadata') is not None:
                    tr['metadata'] = s['metadata']
                if s.get('attachments') is not None:
                    tr['attachments'] = s['attachments']
                tool_results.append(tr)
            tool_calls.append(tc)
        elif pt == 'tool-result':
            tr = {
                'tool_call_id': pd.get('toolCallID'),
                'output': pd.get('output'),
            }
            if pd.get('error') is not None:
                tr['error'] = pd['error']
            tool_results.append(tr)
        elif pt == 'subtask':
            st_entry = {
                'id': pd.get('id'),
                'agent': pd.get('agent'),
                'prompt': pd.get('prompt'),
                'description': pd.get('description'),
                'command': pd.get('command'),
                'model': pd.get('model'),
            }
            st_entry = {k: v for k, v in st_entry.items() if v is not None}
            if st_entry:
                subtasks.append(st_entry)
                tool_calls.append({
                    'id': pd.get('id'),
                    'type': 'subtask',
                    'name': pd.get('agent') or 'subtask',
                    'input': st_entry,
                    'has_result': False,
                })
        elif pt == 'code':
            lang = pd.get('language', '')
            content_parts.append(f"```{lang}\n{txt}\n```")
        elif pt == 'reasoning':
            if txt:
                reasoning_parts.append(txt)
        elif pt == 'file':
            content_parts.append(f"[File: {pd.get('filename', 'unknown')} ({pd.get('mime', '')})]")
        elif pt == 'patch':
            if txt:
                content_parts.append(f"[Patch]\n{txt}")
        elif txt and pt not in {'step-start', 'step-finish'}:
            content_parts.append(txt)
    return {
        'content': '\n'.join(content_parts),
        'tool_calls': tool_calls,
        'tool_results': tool_results,
        'subtasks': subtasks,
        'reasoning': '\n'.join(reasoning_parts),
        'parts': parts_out,
    }


def extract_cli_conversations(storage_dir, raw_parts=False):
    """Extract conversations from CLI JSON storage (with SQLite fallback if needed)."""
    conversations = []
    storage_dir = Path(storage_dir)
    storage_root = str(storage_dir)

    message_dir = storage_dir / 'storage' / 'message'
    part_dir = storage_dir / 'storage' / 'part'

    if not message_dir.exists():
        for db_name in ('opencode.db', 'opencode-local.db'):
            db_path = storage_dir / db_name
            if db_path.exists():
                return extract_sqlite_conversations(db_path, raw_parts=raw_parts)
        print(f"  Message directory not found: {message_dir}")
        return conversations

    session_dirs = [d for d in message_dir.iterdir() if d.is_dir() and d.name.startswith('ses_')]
    print(f"  Found {len(session_dirs)} session directories")

    processed_sessions = set()

    for session_dir_path in session_dirs:
        try:
            session_id = session_dir_path.name
            if session_id in processed_sessions:
                continue
            processed_sessions.add(session_id)

            session_data = None
            session_file = storage_dir / 'storage' / 'session' / 'global' / f'{session_id}.json'
            if session_file.exists():
                session_data = json.loads(read_text_lossless(session_file))

            message_files = sorted(session_dir_path.glob('msg_*.json'))
            if not message_files:
                continue

            messages = []
            all_content = []
            first_message_time = None
            last_message_time = None

            for msg_file in message_files:
                try:
                    msg_data = json.loads(read_text_lossless(msg_file))

                    message = _extract_message_fields(msg_data)
                    message['content'] = ''
                    message['tool_calls'] = []
                    message['tool_results'] = []
                    message['reasoning'] = ''
                    message['parts'] = []

                    ts = message.get('timestamp')
                    if ts:
                        if not first_message_time or ts < first_message_time:
                            first_message_time = ts
                        if not last_message_time or ts > last_message_time:
                            last_message_time = ts

                    mid = msg_data.get('id')
                    message_part_dir = part_dir / mid if mid else None

                    if message_part_dir and message_part_dir.exists():
                        part_files = sorted(message_part_dir.glob('prt_*.json'))
                        parts_raw = []
                        for part_file in part_files:
                            try:
                                part_data = json.loads(read_text_lossless(part_file))
                                parts_raw.append(part_data)
                                ptxt = part_data.get('text', '')
                                if ptxt:
                                    all_content.append(ptxt)
                            except Exception as e:
                                print(f"    Error reading part {part_file}: {e}")
                                continue

                        assembled = _assemble_parts(parts_raw, raw_parts)
                        message['content'] = assembled['content']
                        message['parts'] = assembled['parts']
                        if assembled['tool_calls']:
                            message['tool_calls'] = assembled['tool_calls']
                        if assembled['tool_results']:
                            message['tool_results'] = assembled['tool_results']
                        if assembled.get('subtasks'):
                            message['subtasks'] = assembled['subtasks']
                        if assembled['reasoning']:
                            message['reasoning'] = assembled['reasoning']

                    messages.append(message)

                except Exception as e:
                    print(f"    Error reading message {msg_file}: {e}")
                    continue

            if not messages:
                continue

            combined_content = '\n'.join(all_content)

            conversation = {
                'messages': messages,
                'source': 'opencode-cli',
                'source_root': storage_root,
                'session_id': session_id,
            }

            if session_data:
                conversation['title'] = session_data.get('title')
                conversation['created_at'] = (session_data.get('time') or {}).get('created')
                conversation['updated_at'] = (session_data.get('time') or {}).get('updated')
                conversation['project_id'] = session_data.get('projectID')
                conversation['directory'] = session_data.get('directory')
                conversation['version'] = session_data.get('version')

                if 'slug' in session_data:
                    conversation['slug'] = session_data['slug']
                if 'permission' in session_data:
                    conversation['permission'] = session_data['permission']
                if 'summary' in session_data:
                    conversation['summary'] = session_data['summary']
                if 'parentID' in session_data:
                    conversation['parent_session_id'] = session_data['parentID']
            else:
                conversation['parent_session_id'] = None
                conversation['created_at'] = first_message_time
                conversation['updated_at'] = last_message_time
                conversation['directory'] = extract_directory_from_content(combined_content)
                conversation['project_id'] = extract_project_id_from_content(combined_content)

                for msg in messages:
                    if msg.get('role') == 'user' and msg.get('content'):
                        title = msg['content'][:100].strip()
                        if len(msg['content']) > 100:
                            title += '...'
                        conversation['title'] = title
                        break

                conversation['version'] = 'unknown'

            _attach_sidecar_metadata(conversation, storage_dir, session_id)
            conversations.append(conversation)

        except Exception as e:
            print(f"  Error processing session {session_dir_path}: {e}")
            continue

    return conversations


def extract_sqlite_conversations(db_path, include_events=False, raw_parts=False,
                                 db_records=None, on_conversation=None):
    """Extract conversations from OpenCode 1.2+ SQLite database."""
    conversations = []
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"  Database not found: {db_path}")
        return conversations

    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
        conn.execute("PRAGMA busy_timeout=10000")
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
    except Exception as e:
        print(f"  Error opening database {db_path}: {e}")
        return conversations

    try:
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row['name'] for row in cur.fetchall()}

        project_map = {}
        if 'project' in tables:
            proj_cols = [r['name'] for r in cur.execute("PRAGMA table_info(project)").fetchall()]
            if 'id' in proj_cols:
                for row in cur.execute(f"SELECT {', '.join(proj_cols)} FROM project"):
                    d = dict(row)
                    project_map[d['id']] = d

        workspace_rows = []
        if 'workspace' in tables:
            ws_cols = [r['name'] for r in cur.execute("PRAGMA table_info(workspace)").fetchall()]
            if ws_cols:
                for row in cur.execute(f"SELECT {', '.join(ws_cols)} FROM workspace"):
                    workspace_rows.append(dict(row))

        if 'session' not in tables:
            return conversations

        cur.execute("PRAGMA table_info(session)")
        existing_cols = {row['name'] for row in cur.fetchall()}
        part_cols = (
            {row['name'] for row in cur.execute("PRAGMA table_info(part)").fetchall()}
            if 'part' in tables else set()
        )
        part_has_time = 'time_created' in part_cols
        part_select_sql = (
            "SELECT id, message_id, time_created, data FROM part WHERE session_id = ?"
            if part_has_time else
            "SELECT id, message_id, data FROM part WHERE session_id = ?"
        )
        all_session_cols = [
            'id', 'title', 'directory', 'parent_id', 'project_id', 'version', 'slug',
            'time_created', 'time_updated', 'agent', 'model', 'cost',
            'tokens_input', 'tokens_output', 'tokens_reasoning',
            'tokens_cache_read', 'tokens_cache_write', 'metadata',
            'share_url', 'summary_additions', 'summary_deletions',
            'summary_files', 'summary_diffs', 'revert', 'permission',
            'time_compacting', 'time_archived', 'workspace_id', 'path',
        ]
        cols = [c for c in all_session_cols if c in existing_cols]
        order_col = 'time_created' if 'time_created' in existing_cols else 'rowid'
        cur.execute(f"SELECT {', '.join(cols)} FROM session ORDER BY {order_col}")
        sessions = cur.fetchall()

        msg_cur = conn.cursor()
        ev_cur = conn.cursor() if (include_events and 'event' in tables) else None
        storage_root = str(db_path)
        db_session_metas = []

        for s in sessions:
            try:
                s = dict(s)
                session_id = s['id']
                title = s.get('title')
                directory = s.get('directory')
                parent_id = s.get('parent_id')
                version = s.get('version')
                project_id = s.get('project_id')
                ses_created = s.get('time_created')
                ses_updated = s.get('time_updated')
                agent = s.get('agent')
                model_raw = s.get('model')
                cost = s.get('cost')
                t_input = s.get('tokens_input')
                t_output = s.get('tokens_output')
                t_reasoning = s.get('tokens_reasoning')
                t_cache_read = s.get('tokens_cache_read')
                t_cache_write = s.get('tokens_cache_write')
                metadata_json = s.get('metadata')
                slug = s.get('slug')
                share_url = s.get('share_url')
                summary_additions = s.get('summary_additions')
                summary_deletions = s.get('summary_deletions')
                summary_files = s.get('summary_files')
                summary_diffs = s.get('summary_diffs')
                revert = s.get('revert')
                permission = s.get('permission')
                time_compacting = s.get('time_compacting')
                time_archived = s.get('time_archived')
                workspace_id = s.get('workspace_id')
                session_path = s.get('path')

                msg_cur.execute(
                    "SELECT id, session_id, time_created, data "
                    "FROM message WHERE session_id = ? "
                    "ORDER BY time_created",
                    (session_id,),
                )
                messages_raw = msg_cur.fetchall()
                if not messages_raw:
                    continue

                parts_by_message = defaultdict(list)
                if 'part' in tables:
                    msg_cur.execute(part_select_sql, (session_id,))
                    parts_rows = msg_cur.fetchall()
                    if part_has_time and len(parts_rows) > 1:
                        parts_rows.sort(key=lambda r: (r['time_created'] or 0))
                    for p in parts_rows:
                        parts_by_message[p['message_id']].append(p)

                messages_out = []
                need_content_scan = not directory
                all_content = []
                for msg_row in messages_raw:
                    try:
                        msg_data = json.loads(msg_row['data'])
                    except (json.JSONDecodeError, TypeError):
                        continue

                    message = _extract_message_fields(msg_data)
                    message['content'] = ''
                    message['tool_calls'] = []
                    message['tool_results'] = []
                    message['reasoning'] = ''
                    message['parts'] = []

                    if not message.get('id'):
                        message['id'] = msg_row['id']
                    if not message.get('session_id'):
                        message['session_id'] = msg_row['session_id']
                    if not message.get('timestamp'):
                        message['timestamp'] = msg_row['time_created']

                    parts_raw = parts_by_message.get(msg_row['id'], [])
                    parts_data = []
                    for p in parts_raw:
                        try:
                            pd = json.loads(p['data'])
                            parts_data.append(pd)
                            if need_content_scan and isinstance(pd, dict) and pd.get('text'):
                                all_content.append(pd['text'])
                        except (json.JSONDecodeError, TypeError):
                            continue

                    assembled = _assemble_parts(parts_data, raw_parts)
                    message['content'] = assembled['content']
                    message['parts'] = assembled['parts']
                    if assembled['tool_calls']:
                        message['tool_calls'] = assembled['tool_calls']
                    if assembled['tool_results']:
                        message['tool_results'] = assembled['tool_results']
                    if assembled.get('subtasks'):
                        message['subtasks'] = assembled['subtasks']
                    if assembled['reasoning']:
                        message['reasoning'] = assembled['reasoning']

                    messages_out.append(message)

                if not messages_out:
                    continue

                conv = {
                    'messages': messages_out,
                    'source': 'opencode-sqlite',
                    'source_root': storage_root,
                    'session_id': session_id,
                    'title': title or None,
                    'directory': directory or None,
                    'project_id': project_id,
                    'version': version,
                    'parent_session_id': parent_id,
                    'created_at': ses_created,
                    'updated_at': ses_updated,
                }

                if slug:
                    conv['slug'] = slug
                if share_url:
                    conv['share_url'] = share_url
                if summary_additions is not None or summary_deletions is not None or summary_files is not None or summary_diffs:
                    conv['summary'] = {
                        'additions': summary_additions,
                        'deletions': summary_deletions,
                        'files': summary_files,
                    }
                    if summary_diffs:
                        parsed_diffs = _safe_json_loads(summary_diffs)
                        conv['summary']['diffs'] = parsed_diffs
                        conv['summary_diffs'] = parsed_diffs
                if revert:
                    conv['revert'] = _safe_json_loads(revert)
                if permission:
                    conv['permission'] = _safe_json_loads(permission)
                if time_compacting:
                    conv['time_compacting'] = time_compacting
                if time_archived:
                    conv['time_archived'] = time_archived
                if workspace_id:
                    conv['workspace_id'] = workspace_id
                if session_path:
                    conv['path'] = session_path
                if project_id and project_id in project_map:
                    conv['project'] = project_map[project_id]

                if model_raw:
                    conv['model'] = _safe_json_loads(model_raw)
                if agent:
                    conv['agent'] = agent
                if cost:
                    conv['cost'] = cost
                if t_input or t_output or t_reasoning or t_cache_read or t_cache_write:
                    conv['tokens'] = {
                        'input': t_input,
                        'output': t_output,
                        'reasoning': t_reasoning,
                        'cache_read': t_cache_read,
                        'cache_write': t_cache_write,
                    }
                if metadata_json:
                    md = _safe_json_loads(metadata_json)
                    if md:
                        conv['metadata'] = md

                _attach_sidecar_metadata(conv, db_path.parent, session_id)

                if not conv.get('directory'):
                    combined_content = '\n'.join(all_content)
                    conv['directory'] = extract_directory_from_content(combined_content)
                    if not conv.get('project_id'):
                        conv['project_id'] = extract_project_id_from_content(combined_content)

                if ev_cur is not None:
                    try:
                        ev_cur.execute(
                            "SELECT type, seq, data FROM event "
                            "WHERE aggregate_id = ? ORDER BY seq",
                            (session_id,),
                        )
                        evs_raw = ev_cur.fetchall()
                        if evs_raw:
                            conv['events'] = [
                                {
                                    'type': e['type'],
                                    'seq': e['seq'],
                                    'data': _safe_json_loads(e['data']),
                                }
                                for e in evs_raw
                            ]
                    except Exception as e:
                        print(f"  WARN: could not read events for {session_id} — {e}")

                db_session_metas.append({
                    k: v for k, v in conv.items() if k != 'messages'
                })
                if on_conversation is not None:
                    on_conversation(conv)
                else:
                    conversations.append(conv)

            except Exception as e:
                print(f"  Error processing session {s.get('id')}: {e}")
                continue

        if db_records is not None and (project_map or workspace_rows or db_session_metas):
            rec = {
                'db_path': str(db_path),
                'tables': sorted(tables),
            }
            if project_map:
                rec['projects'] = project_map
            if workspace_rows:
                rec['workspaces'] = workspace_rows
            if db_session_metas:
                rec['sessions'] = db_session_metas
            db_records.append(rec)

    finally:
        conn.close()

    return conversations


def extract_cli_conversations_db(install_dir, include_events=False, raw_parts=False):
    """Compatibility wrapper for direct opencode.db extraction from an install dir."""
    install_dir = Path(install_dir)
    for db_name in ('opencode.db', 'opencode-local.db'):
        db_path = install_dir / db_name
        if db_path.exists():
            return extract_sqlite_conversations(
                db_path, include_events=include_events, raw_parts=raw_parts
            )
    return []


def extract_desktop_conversations(desktop_dir):
    """Extract conversations from Desktop Tauri store files"""
    conversations = []

    dat_files = list(Path(desktop_dir).rglob('*.dat'))
    if not dat_files:
        return conversations

    print(f"  Found {len(dat_files)} .dat store files")

    for dat_file in dat_files:
        store = read_tauri_store(dat_file)
        if not store:
            continue

        for key, value in store.items():
            if not isinstance(value, dict):
                continue

            if 'messages' in value or 'history' in value:
                try:
                    messages = value.get('messages', value.get('history', []))
                    if not messages:
                        continue

                    conversation = {
                        'messages': messages,
                        'source': 'opencode-desktop',
                        'store_key': key,
                        'store_file': str(dat_file.name),
                    }

                    for meta_key in ['session_id', 'title', 'created_at', 'workspace']:
                        if meta_key in value:
                            conversation[meta_key] = value[meta_key]

                    conversations.append(conversation)

                except Exception:
                    continue

    return conversations


def discover_storage_roots_from_paths(path_args):
    """Resolve CLI path args to ('cli', Path) and/or ('sqlite', Path) tuples."""
    roots = []
    seen = set()

    for arg in path_args:
        cand = Path(arg)
        if not cand.exists():
            print(f"  Warning: path does not exist, skipping: {arg}")
            continue

        if cand.suffix.lower() in ('.db', '.sqlite', '.sqlite3'):
            if cand.stat().st_size >= 1024:
                k = cand.resolve().as_posix().lower()
                if k not in seen:
                    seen.add(k)
                    roots.append(('sqlite', cand))
            continue

        own_msg = cand / 'storage' / 'message'
        if own_msg.exists() and own_msg.is_dir():
            key = cand.resolve().as_posix().lower()
            if key not in seen:
                if any(c.name.startswith('ses_') for c in own_msg.iterdir() if c.is_dir()):
                    seen.add(key)
                    roots.append(('cli', cand))
                    continue

        nested = cand / '.local' / 'share' / 'opencode'
        nested_msg = nested / 'storage' / 'message'
        if nested_msg.exists() and nested_msg.is_dir():
            key = nested.resolve().as_posix().lower()
            if key not in seen:
                if any(c.name.startswith('ses_') for c in nested_msg.iterdir() if c.is_dir()):
                    seen.add(key)
                    roots.append(('cli', nested))
                    continue

        for db_name in ('opencode.db', 'opencode-local.db'):
            for base in (cand, nested):
                db = base / db_name
                if db.exists() and db.stat().st_size >= 1024:
                    k = db.resolve().as_posix().lower()
                    if k not in seen:
                        seen.add(k)
                        roots.append(('sqlite', db))

        try:
            for hit in cand.rglob('storage'):
                msg = hit / 'message'
                if msg.exists() and msg.is_dir():
                    root = hit.parent
                    k = root.resolve().as_posix().lower()
                    if k not in seen:
                        if any(c.name.startswith('ses_') for c in msg.iterdir() if c.is_dir()):
                            seen.add(k)
                            roots.append(('cli', root))

            for db_name in ('opencode.db', 'opencode-local.db'):
                for db in cand.rglob(db_name):
                    if db.stat().st_size >= 1024:
                        k = db.resolve().as_posix().lower()
                        if k not in seen:
                            seen.add(k)
                            roots.append(('sqlite', db))
        except (PermissionError, OSError) as e:
            print(f"  Error scanning {cand}: {e}")
            continue

    return roots


def main():
    print("=" * 80)
    print("OPENCODE EXTRACTION")
    print("=" * 80)
    print()

    installations = []
    extra_roots = []

    arg_paths = []
    no_auto = False
    desktop_dir = None
    include_events = False
    raw_parts = False
    arg_export_dir = None

    i = 1
    db_dirs = []
    while i < len(sys.argv):
        a = sys.argv[i]
        if a in ('-h', '--help'):
            print("Usage: extract_opencode.py [PATH...] [--no-auto] [--desktop DIR] [--db FILE] [--export_dir DIR]")
            print("  PATH        opencode storage root dir(s) or SQLite .db file(s).")
            print("  --no-auto   skip default-location auto-discovery.")
            print("  --desktop DIR   add a desktop (Tauri .dat) install dir.")
            print("  --db FILE   explicit path to opencode SQLite database.")
            print("  --events    ALSO extract the 'event' table (append-only change-log).")
            print("  --raw-parts ALSO preserve full raw part JSON (every field).")
            print("  --export_dir DIR  export folder path (default: <cwd>/export/opencode/)")
            return
        elif a == '--no-auto':
            no_auto = True
        elif a == '--desktop':
            i += 1
            if i < len(sys.argv):
                desktop_dir = sys.argv[i]
        elif a == '--db':
            i += 1
            if i < len(sys.argv):
                db_dirs.append(sys.argv[i])
        elif a == '--events':
            include_events = True
        elif a == '--raw-parts':
            raw_parts = True
        elif a in ('--export_dir', '--export-dir'):
            i += 1
            if i < len(sys.argv):
                arg_export_dir = sys.argv[i]
        elif a.startswith('--export_dir=') or a.startswith('--export-dir='):
            arg_export_dir = a.split('=', 1)[1]
        elif a.startswith('--') or a.startswith('-'):
            print(f"  Warning: unknown flag, ignoring: {a}")
        else:
            arg_paths.append(a)
        i += 1

    if db_dirs:
        arg_paths.extend(db_dirs)

    if arg_paths:
        print(f"Resolving {len(arg_paths)} path argument(s)...")
        extra_roots = discover_storage_roots_from_paths(arg_paths)
        print(f"  Discovered {len(extra_roots)} storage root(s) from path args")
        for t, d in extra_roots:
            print(f"    - {d}")

    if no_auto:
        installations = []
    else:
        installations = find_opencode_installations()

    if desktop_dir:
        ddir = Path(desktop_dir)
        if ddir.exists():
            installations.append(('desktop', ddir))
        else:
            print(f"  Warning: desktop dir does not exist: {desktop_dir}")

    all_keys = set((t, d.resolve().as_posix().lower()) for t, d in installations)
    for t, d in extra_roots:
        k = (t, d.resolve().as_posix().lower())
        if k not in all_keys:
            all_keys.add(k)
            installations.append((t, d))

    if not installations:
        print("❌ No OpenCode installations found!")
        print()
        print("Searched locations:")
        print("  CLI defaults: ~/.local/share/opencode (Linux),")
        print("                ~/Library/Application Support/opencode (macOS),")
        print("                %APPDATA%/opencode (Windows)")
        print("  Pass explicit paths as args, e.g.:")
        print("    python extract_opencode.py /path/to/opencode/storage_root")
        return

    n_default = len(installations) - len(extra_roots)
    print(f"✅ Found {max(n_default, 0)} default installation(s)")
    print(f"✅ Found {len(extra_roots)} storage root(s) from path args")
    print(f"✅ Total: {len(installations)} installation(s)")
    print()

    export_dir = resolve_export_dir('opencode', arg_export_dir)
    run_dir = None
    chats_dir = None
    used_ids = set()
    db_records = []

    stats_total = 0
    total_messages = 0
    with_tools = 0
    with_models = 0
    with_reasoning = 0
    with_session_file = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal with_tools, with_models, with_reasoning, with_session_file, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir('opencode', export_dir=export_dir)
        idx = stats_total
        stats_total += 1
        msgs = conv.get('messages', [])
        total_messages += len(msgs)
        if any(m.get('tool_calls') or m.get('tool_results') for m in msgs):
            with_tools += 1
        if any('model' in m for m in msgs):
            with_models += 1
        if any(m.get('reasoning') for m in msgs):
            with_reasoning += 1
        if conv.get('directory'):
            with_session_file += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for install_type, install_dir in installations:
        print(f"Processing {install_type} installation: {install_dir}")
        before = stats_total

        if install_type == 'cli':
            for conv in extract_cli_conversations(install_dir, raw_parts):
                _stream_conv(conv)
        elif install_type == 'sqlite':
            try:
                extract_sqlite_conversations(
                    install_dir, include_events, raw_parts,
                    db_records=db_records, on_conversation=_stream_conv,
                )
            except sqlite3.OperationalError as e:
                print(f"  WARN: DB error — {e}")
        else:
            for conv in extract_desktop_conversations(install_dir):
                _stream_conv(conv)

        print(f"  Extracted {stats_total - before} conversations")
        print()

    if stats_total == 0:
        if db_records:
            run_dir, _ = make_chats_run_dir('opencode', export_dir=export_dir)
            meta_path = write_json_file(run_dir / 'db_metadata.json', {
                'source': 'opencode-sqlite',
                'databases': db_records,
            })
            print(f"   DB metadata: {meta_path}")
        print("❌ No conversation data found!")
        return

    print(f"✅ Total conversations extracted: {stats_total}")

    without_session_file = stats_total - with_session_file

    print(f"Total messages: {total_messages}")
    print(f"With tool use: {with_tools}")
    print(f"With model info: {with_models}")
    print(f"With reasoning: {with_reasoning}")
    print(f"Full metadata (has session file): {with_session_file}")
    print(f"Reconstructed (no session file): {without_session_file}")
    print()

    print(f"✅ Saved {stats_total} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024:.2f} KB")

    if db_records:
        meta_path = write_json_file(run_dir / 'db_metadata.json', {
            'source': 'opencode-sqlite',
            'databases': db_records,
        })
        print(f"   DB metadata: {meta_path}")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
