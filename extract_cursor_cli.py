#!/usr/bin/env python3
"""Extract cursor-agent CLI conversations (~/.cursor/chats/*/*/store.db).

This is the terminal `cursor-agent` / Composer CLI history, which the GUI
extractor (extract_cursor.py) does NOT cover. Each agent session is a
content-addressed blob store:
  - `blobs` table: id (sha256 hex) -> data. Message blobs are JSON
    ({role, content, id, ...}); tree nodes are protobuf-framed lists of
    32-byte child blob-id references (frame = 0x0a 0x20 <32 bytes>).
  - `meta` table: single hex-encoded JSON row with agentId,
    latestRootBlobId, name, mode, createdAt.
Walking refs from latestRootBlobId reconstructs messages in order.
"""
import json
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    make_chats_run_dir,
    parse_export_dir_arg,
    write_chat_record,
    write_json_file,
)


def find_chat_roots():
    """cursor-agent stores CLI chats under ~/.cursor/chats on every platform."""
    root = Path.home() / '.cursor' / 'chats'
    return [root] if root.exists() else []


def parse_ref_list(data):
    """Parse a protobuf-framed tree node into ordered 32-byte blob-id refs."""
    refs = []
    i = 0
    n = len(data)
    while i < n - 1:
        if data[i] == 0x0A and data[i + 1] == 0x20 and i + 34 <= n:
            refs.append(data[i + 2:i + 34].hex())
            i += 34
        else:
            i += 1
    return refs


def resolve_messages(conn, root_id):
    """Depth-first flatten from root_id into ordered message dicts."""
    messages = []
    visited = set()

    def walk(bid):
        if bid in visited:
            return
        visited.add(bid)
        row = conn.execute('SELECT data FROM blobs WHERE id=?', (bid,)).fetchone()
        if not row:
            return
        data = row[0]
        try:
            obj = json.loads(data)
            if isinstance(obj, dict) and 'role' in obj:
                messages.append(obj)
                return
        except (ValueError, UnicodeDecodeError):
            pass
        for ref in parse_ref_list(data):
            walk(ref)

    walk(root_id)
    return messages


def load_meta(conn):
    row = conn.execute('SELECT value FROM meta LIMIT 1').fetchone()
    if not row:
        return {}
    try:
        return json.loads(bytes.fromhex(row[0]).decode('utf-8', 'replace'))
    except Exception:
        return {}


def has_code(messages):
    for m in messages:
        c = m.get('content')
        blob = c if isinstance(c, str) else json.dumps(c)
        if '```' in blob or 'tool-result' in blob or 'tool-call' in blob:
            return True
    return False


def extract_store(db_path, chat_id, db_records=None, on_conversation=None):
    db_path = Path(db_path)
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True)
    except sqlite3.Error:
        return None
    try:
        meta = load_meta(conn)
        root_id = meta.get('latestRootBlobId')
        if not root_id:
            return None
        messages = resolve_messages(conn, root_id)
        if not messages:
            return None
        if db_records is not None and meta:
            db_records.append({
                'db_path': str(db_path),
                'chat_id': chat_id,
                'meta': meta,
            })
        conv = {
            'messages': messages,
            'source': 'cursor-agent-cli',
            'chat_id': chat_id,
            'agent_id': meta.get('agentId'),
            'title': meta.get('name'),
            'mode': meta.get('mode'),
            'created_at': meta.get('createdAt'),
            'has_code_context': has_code(messages),
            'has_diffs': any(
                'diff' in json.dumps(m.get('content', '')) for m in messages
            ),
        }
        extra_meta = {
            k: v for k, v in meta.items()
            if k not in ('agentId', 'name', 'mode', 'createdAt')
        }
        if extra_meta:
            conv['store_metadata'] = extra_meta
        if on_conversation is not None:
            on_conversation(conv)
        return conv
    finally:
        conn.close()


def main():
    export_dir = parse_export_dir_arg('cursor_cli')
    print('=' * 80)
    print('CURSOR-AGENT CLI EXTRACTION (~/.cursor/chats)')
    print('=' * 80)

    roots = find_chat_roots()
    if not roots:
        print('No ~/.cursor/chats found.')
        return

    run_dir = None
    chats_dir = None
    used_ids = set()
    db_records = []

    total_convs = 0
    total_msgs = 0
    complete = 0
    roles = defaultdict(int)
    with_code = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, total_convs, total_msgs, complete
        nonlocal with_code, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir('cursor_cli', export_dir=export_dir)
        msgs = conv.get('messages', [])
        idx = total_convs
        for m in msgs:
            roles[m.get('role', '?')] += 1
        total_msgs += len(msgs)
        if any(m.get('role') == 'assistant' for m in msgs):
            complete += 1
        if conv.get('has_code_context'):
            with_code += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        total_convs += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for root in roots:
        dbs = sorted(root.glob('*/*/store.db'))
        print(f'Scanning {root}: {len(dbs)} store.db files')
        for db in dbs:
            chat_id = db.parent.parent.name
            extract_store(db, chat_id, db_records=db_records, on_conversation=_stream_conv)

    if total_convs == 0:
        print('No conversations reconstructed.')
        return

    print()
    print(f'Total conversations: {total_convs:,}')
    print(f'Complete (has assistant): {complete:,}')
    print(f'Total messages: {total_msgs:,}')
    print(f'By role: {dict(roles)}')
    print(f'With code/tool context: {with_code:,}')

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('cursor_cli', export_dir=export_dir)

    print(f'\nSaved {total_convs} chat(s) to: {chats_dir} ({total_bytes / 1024 / 1024:.2f} MB)')

    if db_records:
        meta_path = write_json_file(
            run_dir / 'db_metadata.json',
            {'source': 'cursor-agent-cli', 'databases': db_records},
        )
        print(f'DB metadata: {meta_path}')


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
