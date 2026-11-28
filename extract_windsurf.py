#!/usr/bin/env python3
"""
Extract ALL Windsurf chat and agent data from all projects
Includes: messages, code context, diffs, file references
Auto-discovers Windsurf installations on the device
"""

import json
import os
import platform
import sqlite3
from collections import defaultdict
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    make_chats_run_dir,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_record,
    write_json_file,
)


def find_windsurf_installations():
    """Find all Windsurf installation directories"""
    system = platform.system()
    home = Path.home()

    locations = []
    windsurf_patterns = ['Windsurf', 'windsurf', '.windsurf']

    if system == "Darwin":  # macOS
        base_dirs = [
            home / "Library/Application Support",
            home / ".config",
        ]
    elif system == "Linux":
        base_dirs = [
            home / ".config",
            home / ".local/share",
        ]
    elif system == "Windows":
        base_dirs = [
            Path(os.environ.get('APPDATA', home / 'AppData/Roaming')),
            Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local')),
        ]
    else:
        base_dirs = [home / ".config"]

    for base_dir in base_dirs:
        if not base_dir.exists():
            continue

        for pattern in windsurf_patterns:
            windsurf_dir = base_dir / pattern
            if windsurf_dir.exists():
                locations.append(windsurf_dir)

    return list(set(locations))


def extract_windsurf_chat(db_path, workspace_id, db_records=None, on_conversation=None):
    """Extract Windsurf chat conversations (similar to VSCode/Cursor format)"""
    conversations = []
    db_path = Path(db_path)
    conn = None

    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()

        keys_to_try = [
            'workbench.panel.aichat.view.aichat.chatdata',
            'aiChat.chatdata',
            'chat.data',
            'cascade.chatdata',
        ]

        ws_meta = None
        workspace_json = db_path.parent / 'workspace.json'
        if workspace_json.exists():
            try:
                ws_meta = json.loads(read_text_lossless(workspace_json))
            except (json.JSONDecodeError, OSError):
                ws_meta = None

        matched_keys = []
        for key in keys_to_try:
            try:
                cursor.execute("SELECT value FROM ItemTable WHERE key = ?", (key,))
                result = cursor.fetchone()

                if result:
                    data = json.loads(result[0])
                    matched_keys.append(key)

                    if 'tabs' in data:
                        for tab in data['tabs']:
                            if 'bubbles' in tab and len(tab['bubbles']) > 0:
                                messages = []
                                code_context = []

                                for bubble in tab['bubbles']:
                                    bubble_type = bubble.get('type')
                                    content = bubble.get('rawText', bubble.get('text', ''))
                                    b_role = bubble.get('role')
                                    role = (
                                        'user' if bubble_type == 'user' or b_role == 'user'
                                        else ('system' if bubble_type == 'system' or b_role == 'system'
                                              else (b_role or 'assistant'))
                                    )

                                    msg = {
                                        'role': role,
                                        'content': content,
                                    }
                                    if bubble.get('createdAt') is not None:
                                        msg['timestamp'] = bubble['createdAt']
                                    for mkey in ('modelId', 'model', 'modelName'):
                                        if bubble.get(mkey):
                                            msg['model'] = bubble[mkey]
                                            break
                                    for opt_k, dst_k in (
                                        ('thinking', 'thinking'),
                                        ('reasoning', 'reasoning'),
                                        ('toolCalls', 'tool_calls'),
                                        ('tool_calls', 'tool_calls'),
                                        ('toolResults', 'tool_results'),
                                        ('tool_results', 'tool_results'),
                                        ('command', 'command'),
                                        ('suggestedCodeBlocks', 'suggested_code_blocks'),
                                        ('diffHistories', 'diff_histories'),
                                        ('subagents', 'subagents'),
                                    ):
                                        if bubble.get(opt_k) is not None:
                                            msg[dst_k] = bubble[opt_k]

                                    if 'selections' in bubble and bubble['selections']:
                                        ctx = []
                                        for sel in bubble['selections']:
                                            if 'uri' in sel and 'fsPath' in sel['uri']:
                                                ctx.append({
                                                    'file': sel['uri']['fsPath'],
                                                    'code': sel.get('text', sel.get('rawText', '')),
                                                    'range': sel.get('range'),
                                                })
                                        if ctx:
                                            msg['code_context'] = ctx
                                            code_context.extend(ctx)

                                    if 'suggestedDiffs' in bubble:
                                        msg['suggested_diffs'] = bubble['suggestedDiffs']

                                    messages.append(msg)

                                if messages:
                                    conv = {
                                        'messages': messages,
                                        'source': 'windsurf-chat',
                                        'chat_title': tab.get('chatTitle'),
                                        'tab_id': tab.get('tabId'),
                                        'workspace_id': workspace_id,
                                        'has_code_context': len(code_context) > 0,
                                    }
                                    if ws_meta:
                                        conv['workspace_metadata'] = ws_meta
                                    if on_conversation is not None:
                                        on_conversation(conv)
                                    else:
                                        conversations.append(conv)

                    break

            except Exception:
                continue

        if db_records is not None and (ws_meta or matched_keys):
            entry = {
                'db_path': str(db_path),
                'workspace_id': workspace_id,
                'matched_keys': matched_keys,
            }
            if ws_meta:
                entry['workspace'] = ws_meta
            db_records.append(entry)

    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    return conversations


def extract_windsurf_agent(global_db_path, db_records=None, on_conversation=None):
    """Extract Windsurf agent/flow conversations"""
    conversations = []
    global_db_path = Path(global_db_path)
    conn = None

    try:
        conn = sqlite3.connect(global_db_path.resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()

        tables = [row[0] for row in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )]

        agent_meta_rows = []
        if 'cursorDiskKV' in tables:
            rows = cursor.execute(
                "SELECT key, value FROM cursorDiskKV "
                "WHERE key LIKE 'composerData:%' OR key LIKE 'agentData:%' OR key LIKE 'flowData:%'"
            )
            for key, value in rows:
                if not value:
                    continue

                try:
                    data = json.loads(value)
                    conv = extract_agent_conversation(data, key)
                    if conv:
                        if on_conversation is not None:
                            on_conversation(conv)
                        else:
                            conversations.append(conv)
                    if isinstance(data, dict):
                        extra = {k: v for k, v in data.items() if k != 'conversation'}
                        if extra:
                            agent_meta_rows.append({'key': key, 'metadata': extra})
                except Exception:
                    continue

        if 'ItemTable' in tables:
            rows = cursor.execute(
                "SELECT key, value FROM ItemTable "
                "WHERE key LIKE '%agent%' OR key LIKE '%flow%' OR key LIKE '%cascade%'"
            )
            for key, value in rows:
                if not value:
                    continue

                try:
                    data = json.loads(value)
                    conv = extract_agent_conversation(data, key)
                    if conv:
                        if on_conversation is not None:
                            on_conversation(conv)
                        else:
                            conversations.append(conv)
                    if isinstance(data, dict):
                        extra = {k: v for k, v in data.items() if k != 'conversation'}
                        if extra:
                            agent_meta_rows.append({'key': key, 'metadata': extra})
                except Exception:
                    continue

        if db_records is not None and agent_meta_rows:
            db_records.append({
                'db_path': str(global_db_path),
                'tables': tables,
                'items': agent_meta_rows,
            })

    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    return conversations


def extract_agent_conversation(data, key):
    """Extract agent conversation from data object"""
    if not isinstance(data, dict):
        return None

    messages = []

    if 'conversation' in data and isinstance(data['conversation'], list):
        for bubble in data['conversation']:
            bubble_type = bubble.get('type')
            text = bubble.get('text', '')

            if bubble_type == 1 or bubble.get('role') == 'user':
                msg = {
                    'role': 'user',
                    'content': text,
                }
                if bubble.get('createdAt') is not None:
                    msg['timestamp'] = bubble['createdAt']

                if 'context' in bubble:
                    context = bubble['context']
                    if isinstance(context, dict) and 'selections' in context:
                        ctx = []
                        for sel in context['selections']:
                            if 'uri' in sel and 'fsPath' in sel['uri']:
                                ctx.append({
                                    'file': sel['uri']['fsPath'],
                                    'code': sel.get('text', sel.get('rawText', '')),
                                    'range': sel.get('range'),
                                })
                        if ctx:
                            msg['code_context'] = ctx

                messages.append(msg)

            elif bubble_type in (2, 3) or bubble.get('role') in ('assistant', 'system', 'developer'):
                role = (
                    'system' if (bubble_type == 3 or bubble.get('role') in ('system', 'developer'))
                    else 'assistant'
                )
                msg = {
                    'role': role,
                    'content': text,
                }
                if bubble.get('createdAt') is not None:
                    msg['timestamp'] = bubble['createdAt']
                for mkey in ('modelId', 'model', 'modelName'):
                    if bubble.get(mkey):
                        msg['model'] = bubble[mkey]
                        break
                for opt_k, dst_k in (
                    ('thinking', 'thinking'),
                    ('reasoning', 'reasoning'),
                    ('toolCalls', 'tool_calls'),
                    ('tool_calls', 'tool_calls'),
                    ('suggestedCodeBlocks', 'suggested_code_blocks'),
                    ('diffHistories', 'diff_histories'),
                    ('toolResults', 'tool_results'),
                    ('tool_results', 'tool_results'),
                    ('command', 'command'),
                    ('subagents', 'subagents'),
                ):
                    if bubble.get(opt_k):
                        msg[dst_k] = bubble[opt_k]

                messages.append(msg)

    if messages:
        return {
            'messages': messages,
            'source': 'windsurf-agent',
            'name': data.get('name', 'Untitled'),
            'status': data.get('status'),
            'created_at': data.get('createdAt'),
            'updated_at': data.get('lastUpdatedAt'),
        }

    return None


def main():
    export_dir = parse_export_dir_arg('windsurf')
    print("=" * 80)
    print("WINDSURF COMPLETE DATA EXTRACTION (Chat + Agent)")
    print("=" * 80)
    print()

    print("🔍 Searching for Windsurf installations...")
    installations = find_windsurf_installations()

    if not installations:
        print("❌ No Windsurf installations found!")
        return

    print(f"✅ Found {len(installations)} installation(s):")
    for inst in installations:
        print(f"   - {inst}")
    print()

    run_dir = None
    chats_dir = None
    used_ids = set()
    stats = defaultdict(int)
    db_records = []

    total_convs = 0
    total_messages = 0
    with_code = 0
    complete = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, total_convs, total_messages
        nonlocal with_code, complete, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir('windsurf', export_dir=export_dir)
        msgs = conv.get('messages', [])
        idx = total_convs
        total_messages += len(msgs)
        if conv.get('has_code_context'):
            with_code += 1
        if any(m.get('role') == 'assistant' for m in msgs):
            complete += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        total_convs += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for installation in installations:
        print(f"📂 Processing: {installation}")

        workspace_storage = installation / 'User/workspaceStorage'
        if workspace_storage.exists():
            workspace_count = 0
            for workspace in workspace_storage.iterdir():
                if workspace.is_dir():
                    db_file = workspace / 'state.vscdb'
                    if db_file.exists():
                        before = total_convs
                        extract_windsurf_chat(
                            db_file, workspace.name, db_records=db_records,
                            on_conversation=_stream_conv,
                        )
                        workspace_count += total_convs - before

            print(f"   ✅ Chat mode: {workspace_count} conversations")
            stats['chat'] += workspace_count

        global_storage = installation / 'User/globalStorage/state.vscdb'
        if global_storage.exists():
            before = total_convs
            extract_windsurf_agent(
                global_storage, db_records=db_records, on_conversation=_stream_conv
            )
            agent_count = total_convs - before
            print(f"   ✅ Agent/Flow: {agent_count} conversations")
            stats['agent'] += agent_count
        else:
            print("   ⚠️  No global storage found")

    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Total conversations: {total_convs:,}")
    print(f"  Chat mode: {stats['chat']:,}")
    print(f"  Agent/Flow: {stats['agent']:,}")

    if total_convs == 0:
        print("No conversations found!")
        return

    print(f"Complete conversations: {complete:,}")
    print(f"Total messages: {total_messages:,}")
    print(f"With code context: {with_code:,}")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('windsurf', export_dir=export_dir)

    print(f"✅ Saved {total_convs} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")

    if db_records:
        meta_path = write_json_file(
            run_dir / 'db_metadata.json',
            {'source': 'windsurf', 'databases': db_records},
        )
        print(f"   DB metadata: {meta_path}")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
