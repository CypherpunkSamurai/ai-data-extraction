#!/usr/bin/env python3
"""
Extract ALL Trae chat and agent data from all projects
Includes: messages, code context, diffs, file references
Auto-discovers Trae installations on the device
"""

import json
import os
import platform
import sqlite3
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    iter_text_lossless,
    make_chats_run_dir,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_record,
    write_json_file,
)


def find_trae_installations():
    """Find all Trae installation directories"""
    system = platform.system()
    home = Path.home()

    locations = []
    trae_patterns = ['trae', '.trae', 'Trae']

    if system == "Darwin":  # macOS
        base_dirs = [
            home / "Library/Application Support",
            home / ".config",
            home,
        ]
    elif system == "Linux":
        base_dirs = [
            home / ".config",
            home / ".local/share",
            home,
        ]
    elif system == "Windows":
        base_dirs = [
            Path(os.environ.get('APPDATA', home / 'AppData/Roaming')),
            Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local')),
            home,
        ]
    else:
        base_dirs = [home / ".config", home]

    for base_dir in base_dirs:
        if not base_dir.exists():
            continue

        for pattern in trae_patterns:
            trae_dir = base_dir / pattern
            if trae_dir.exists():
                locations.append(trae_dir)

    return list(set(locations))


def extract_trae_data(installation, db_records=None, on_conversation=None):
    """Extract Trae conversations from various storage formats"""
    conversations = []

    def _emit(conv):
        if on_conversation is not None:
            on_conversation(conv)
        else:
            conversations.append(conv)

    projects_dir = installation / 'projects'
    if projects_dir.exists():
        for project in projects_dir.iterdir():
            if project.is_dir():
                for jsonl_file in project.glob('*.jsonl'):
                    extract_from_jsonl(jsonl_file, 'trae', on_conversation=_emit)

    for db_file in installation.rglob('*.db'):
        extract_from_sqlite(db_file, 'trae', db_records=db_records, on_conversation=_emit)

    for vscdb_file in installation.rglob('*.vscdb'):
        extract_from_sqlite(vscdb_file, 'trae', db_records=db_records, on_conversation=_emit)

    sessions_dir = installation / 'sessions'
    if sessions_dir.exists():
        for jsonl_file in sessions_dir.rglob('*.jsonl'):
            extract_from_jsonl(jsonl_file, 'trae', on_conversation=_emit)

    return conversations


def extract_from_jsonl(jsonl_file, source, on_conversation=None):
    """Extract conversations from JSONL format"""
    conversations = []

    try:
        messages = []
        metadata = {}

        for line in iter_text_lossless(jsonl_file):
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue

                msg_type = obj.get('type', obj.get('role'))

                if msg_type in ['user', 'user_message']:
                    content = obj.get('message', obj.get('content', ''))
                    msg = {
                        'role': 'user',
                        'content': content,
                        'timestamp': obj.get('timestamp'),
                    }

                    if 'context' in obj:
                        msg['context'] = obj['context']
                    if 'files' in obj:
                        msg['files'] = obj['files']

                    messages.append(msg)

                elif msg_type in ['assistant', 'agent', 'agent_message', 'system', 'developer', 'tool', 'tool_result']:
                    role_val = 'assistant' if msg_type in ('agent', 'agent_message') else msg_type
                    content = obj.get('message', obj.get('content', ''))
                    msg = {
                        'role': role_val,
                        'content': content,
                        'timestamp': obj.get('timestamp'),
                    }

                    for opt_k in ('model', 'thinking', 'reasoning', 'tool_use',
                                  'tool_calls', 'toolCalls', 'tool_results',
                                  'toolResults', 'diffs', 'edits', 'subagent',
                                  'tool_call_id', 'tool_name'):
                        if opt_k in obj and obj[opt_k] is not None:
                            msg[opt_k] = obj[opt_k]

                    messages.append(msg)

                elif msg_type == 'metadata':
                    metadata.update(obj.get('data', {}))

                else:
                    messages.append({
                        'role': str(msg_type or 'unknown'),
                        'content': obj.get('message', obj.get('content', '')),
                        'timestamp': obj.get('timestamp'),
                        'raw_event': obj,
                    })

            except json.JSONDecodeError:
                continue

        if messages:
            conv = {
                'messages': messages,
                'source': source,
                'source_file': str(jsonl_file),
                **metadata,
            }
            if on_conversation is not None:
                on_conversation(conv)
            else:
                conversations.append(conv)

    except Exception as e:
        print(f"Error processing {jsonl_file}: {e}")

    return conversations


def extract_from_sqlite(db_file, source, db_records=None, on_conversation=None):
    """Extract conversations from SQLite database"""
    conversations = []
    db_file = Path(db_file)
    conn = None

    try:
        conn = sqlite3.connect(db_file.resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()

        try:
            tables = [row[0] for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )]

            matched_meta = []
            if 'ItemTable' in tables:
                rows = cursor.execute(
                    "SELECT key, value FROM ItemTable "
                    "WHERE key LIKE '%chat%' OR key LIKE '%conversation%' OR key LIKE '%agent%'"
                )
                for key, value in rows:
                    if not value:
                        continue

                    try:
                        data = json.loads(value)
                        conv = extract_conversation_from_data(data, source, str(db_file))
                        if conv:
                            if on_conversation is not None:
                                on_conversation(conv)
                            else:
                                conversations.append(conv)
                            extra = {
                                k: v for k, v in data.items()
                                if k not in ('messages', 'conversation')
                            }
                            if extra:
                                matched_meta.append({'key': key, 'metadata': extra})
                        elif isinstance(data, dict) and data:
                            matched_meta.append({'key': key, 'metadata': data})
                    except Exception:
                        continue

            workspace_json = db_file.parent / 'workspace.json'
            ws_meta = None
            if workspace_json.exists():
                try:
                    ws_meta = json.loads(read_text_lossless(workspace_json))
                except (json.JSONDecodeError, OSError):
                    ws_meta = None

            if db_records is not None and (matched_meta or ws_meta):
                entry = {'db_path': str(db_file), 'tables': tables}
                if ws_meta:
                    entry['workspace'] = ws_meta
                if matched_meta:
                    entry['items'] = matched_meta
                db_records.append(entry)

        except Exception:
            pass

    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    return conversations


def extract_conversation_from_data(data, source, source_file):
    """Extract conversation from data object"""
    if not isinstance(data, dict):
        return None

    messages = []

    if 'messages' in data:
        messages = data['messages']
    elif 'conversation' in data:
        conv_data = data['conversation']
        if isinstance(conv_data, list):
            for item in conv_data:
                if isinstance(item, dict) and 'role' in item:
                    messages.append(item)

    if messages:
        return {
            'messages': messages,
            'source': source,
            'source_file': source_file,
            **{k: v for k, v in data.items() if k not in ['messages', 'conversation']},
        }

    return None


def main():
    export_dir = parse_export_dir_arg('trae')
    print("=" * 80)
    print("TRAE COMPLETE DATA EXTRACTION (Chat + Agent)")
    print("=" * 80)
    print()

    print("🔍 Searching for Trae installations...")
    installations = find_trae_installations()

    if not installations:
        print("❌ No Trae installations found!")
        return

    print(f"✅ Found {len(installations)} installation(s):")
    for inst in installations:
        print(f"   - {inst}")
    print()

    run_dir = None
    chats_dir = None
    used_ids = set()
    installation_stats = {}
    db_records = []

    total_convs = 0
    total_messages = 0
    with_tools = 0
    complete = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, total_convs, total_messages
        nonlocal with_tools, complete, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir('trae', export_dir=export_dir)
        msgs = conv.get('messages', [])
        idx = total_convs
        total_messages += len(msgs)
        if any('tool_use' in m or 'diffs' in m or 'edits' in m for m in msgs):
            with_tools += 1
        if any(m.get('role') == 'assistant' for m in msgs):
            complete += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        total_convs += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for installation in installations:
        print(f"📂 Processing: {installation}")
        before = total_convs
        extract_trae_data(installation, db_records=db_records, on_conversation=_stream_conv)
        count = total_convs - before
        if count:
            installation_stats[str(installation)] = count
            print(f"   ✅ {count} conversations")
        else:
            print("   ⚠️  No conversations found")

    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Total conversations: {total_convs:,}")

    if total_convs == 0:
        print("No conversations found!")
        return

    print(f"Complete conversations: {complete:,}")
    print(f"Total messages: {total_messages:,}")
    print(f"With tool use/diffs: {with_tools:,}")
    print()

    print("Breakdown by installation:")
    for inst, count in sorted(installation_stats.items(), key=lambda x: -x[1]):
        print(f"  {Path(inst).name:20} {count:5,} conversations")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('trae', export_dir=export_dir)

    print(f"✅ Saved {total_convs} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")

    if db_records:
        meta_path = write_json_file(
            run_dir / 'db_metadata.json',
            {'source': 'trae', 'databases': db_records},
        )
        print(f"   DB metadata: {meta_path}")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
