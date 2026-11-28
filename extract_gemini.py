#!/usr/bin/env python3
"""
Extract ALL Google Gemini CLI chat data
Includes: messages, thoughts (reasoning), token usage, model info, tool calls
Auto-discovers Gemini CLI installations on the device

Only extracts the **gemini CLI** conversations (readable session files under
~/.gemini/tmp/<project>/chats/). The separate Antigravity (Gemini 3) app
storage — where conversation bodies are encrypted — is handled by the
companion script `extract_antigravity.py`.

Two on-disk formats are supported:
  * Legacy JSON  — tmp/<project>/chats/session-*.json  (whole-file dict with
                   a top-level "messages" array).
  * New JSONL    — tmp/<project>/chats/session-*.jsonl (line 0 = session
                   header; following lines = message dicts or incremental
                   "$set" updates, e.g. {"$set": {"messages": [...]}}).

Message "content" may be a plain string OR a list of parts
([{"text": ...}, {"functionCall": {...}}], …); both are normalized to text.
Sessions that only contain info/error lines (login prompts, update notices)
are stubs and are skipped, with a count reported. Conversations saved as
multiple snapshot files (same session_id across project dirs or runs) are
deduplicated keeping the richest copy.
"""

import json
import os
import platform
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    iter_text_lossless,
    make_chats_run_dir,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_record,
)


def find_gemini_installations():
    """Find all Gemini CLI installation directories"""
    system = platform.system()
    home = Path.home()

    locations = []
    gemini_patterns = ['gemini', '.gemini']

    if system == "Darwin":  # macOS
        base_dirs = [
            home,
            home / ".config",
        ]
    elif system == "Linux":
        base_dirs = [
            home / ".gemini",
            home / ".config/gemini",
            home / ".local/share/gemini",
            home,
        ]
    elif system == "Windows":
        base_dirs = [
            Path(os.environ.get('USERPROFILE', home)) / ".gemini",
            Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local')) / "gemini",
            home,
        ]
    else:
        base_dirs = [home / ".gemini", home / ".config", home]

    for base_dir in base_dirs:
        if not base_dir.exists():
            continue

        for pattern in gemini_patterns:
            gemini_dir = base_dir / pattern
            if gemini_dir.exists():
                locations.append(gemini_dir)

    return list(set(locations))


def _normalize_content(content):
    """Normalize a Gemini message 'content' to a plain string.

    Newer Gemini CLI versions store content as either a plain string or a
    list of parts, e.g. [{"text": "..."}, {"functionCall": {...}}].
    """
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get('text'):
                    parts.append(p['text'])
                elif 'functionCall' in p:
                    fc = p['functionCall'] or {}
                    parts.append(
                        f"[function_call: {fc.get('name', '?')} "
                        f"{json.dumps(fc.get('args') or {}, ensure_ascii=False)}]"
                    )
                elif 'functionResponse' in p:
                    parts.append(json.dumps(p, ensure_ascii=False))
                else:
                    parts.append(json.dumps(p, ensure_ascii=False))
            else:
                parts.append(str(p))
        return '\n'.join(parts)
    return str(content)


def _normalize_message(msg):
    """Normalize a single Gemini CLI message dict -> standardized dict.

    Returns None for info/error lines (session-level noise, not a turn).
    """
    if not isinstance(msg, dict):
        return None

    msg_type = msg.get('type')
    content = _normalize_content(msg.get('content', ''))
    if not content:
        content = _normalize_content(msg.get('displayContent', ''))
    timestamp = msg.get('timestamp')

    if msg_type == 'user':
        normalized = {
            'role': 'user',
            'content': content,
            'timestamp': timestamp,
        }
    elif msg_type == 'gemini':
        normalized = {
            'role': 'assistant',
            'content': content,
            'timestamp': timestamp,
        }
        if msg.get('model'):
            normalized['model'] = msg['model']
        if msg.get('thoughts'):
            normalized['thoughts'] = msg['thoughts']
        if msg.get('tokens'):
            normalized['tokens'] = msg['tokens']
        if msg.get('toolCalls'):
            normalized['tool_calls'] = msg['toolCalls']
    elif msg_type in ('info', 'error'):
        return None
    else:
        normalized = {
            'role': msg_type or 'unknown',
            'content': content,
            'timestamp': timestamp,
        }
    return normalized


def extract_gemini_session_jsonl(session_file):
    """Extract conversation from a new-format Gemini CLI session JSONL file.

    Format: line 0 is the session header {sessionId, projectHash, startTime,
    lastUpdated, kind}; subsequent lines are either message dicts
    {id, timestamp, type, content, thoughts, tokens, model, toolCalls} or
    incremental "$set" updates (e.g. {"$set": {"lastUpdated": ...}} or
    {"$set": {"messages": [...]}}). Messages are deduplicated by their id.
    """
    header = {}
    messages_by_id = {}

    try:
        for line in iter_text_lossless(session_file):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            if 'type' not in obj:
                if 'sessionId' in obj:
                    header = obj
                elif '$set' in obj:
                    msgs = (obj.get('$set') or {}).get('messages')
                    if isinstance(msgs, list):
                        for idx, m in enumerate(msgs):
                            if isinstance(m, dict):
                                mid = m.get('id') or f'_set_{len(messages_by_id)}_{idx}'
                                messages_by_id[mid] = m
                continue

            mid = obj.get('id') or f'_line_{len(messages_by_id)}'
            messages_by_id[mid] = obj
    except OSError:
        return None

    if not messages_by_id:
        return None

    messages = []
    session_lines = []
    for msg in messages_by_id.values():
        normalized = _normalize_message(msg)
        if normalized:
            messages.append(normalized)
        else:
            session_lines.append(msg)

    if not messages and not session_lines:
        return None

    conv = {
        'source': 'gemini-cli',
        'session_format': 'jsonl',
        'messages': messages,
        'session_id': header.get('sessionId'),
        'project_hash': header.get('projectHash'),
        'start_time': header.get('startTime'),
        'last_updated': header.get('lastUpdated'),
        'source_file': str(session_file),
    }
    if session_lines:
        conv['session_level_lines'] = session_lines
    for hkey, ckey in (
        ('kind', 'kind'),
        ('model', 'model'),
        ('systemInstruction', 'system_instruction'),
        ('systemPrompt', 'system_prompt'),
        ('tools', 'tools'),
        ('directories', 'directories'),
    ):
        if header.get(hkey) is not None:
            conv[ckey] = header[hkey]
    return conv


def extract_gemini_session(session_file):
    """Extract conversation from a Gemini CLI session file (.json or .jsonl)."""
    if session_file.suffix == '.jsonl':
        return extract_gemini_session_jsonl(session_file)

    try:
        data = json.loads(read_text_lossless(session_file))
    except (json.JSONDecodeError, OSError):
        return None

    if not isinstance(data, dict):
        return None
    if 'messages' not in data or not data['messages']:
        return None

    messages = []
    session_lines = []
    for msg in data['messages']:
        normalized = _normalize_message(msg)
        if normalized:
            messages.append(normalized)
        else:
            session_lines.append(msg)

    if not messages and not session_lines:
        return None

    conv = {
        'source': 'gemini-cli',
        'session_format': 'json',
        'messages': messages,
        'session_id': data.get('sessionId'),
        'project_hash': data.get('projectHash'),
        'start_time': data.get('startTime'),
        'last_updated': data.get('lastUpdated'),
        'source_file': str(session_file),
    }
    if session_lines:
        conv['session_level_lines'] = session_lines
    for hkey, ckey in (
        ('kind', 'kind'),
        ('model', 'model'),
        ('systemInstruction', 'system_instruction'),
        ('systemPrompt', 'system_prompt'),
        ('tools', 'tools'),
        ('directories', 'directories'),
    ):
        if data.get(hkey) is not None:
            conv[ckey] = data[hkey]
    return conv


def find_all_gemini_sessions(installation):
    """Find all Gemini CLI session files in an installation.

    Covers both the legacy JSON and the new JSONL session formats under
    tmp/<project>/chats/ as well as any subagent session transcripts.
    """
    seen = {}

    tmp_dir = installation / 'tmp'
    if tmp_dir.exists():
        for pat in ('chats/session-*.json', 'chats/*.jsonl', 'subagents/*.jsonl', 'agent-*.jsonl'):
            for p in sorted(tmp_dir.rglob(pat)):
                seen[str(p)] = p

    return sorted(seen.values())


def main():
    export_dir = parse_export_dir_arg('gemini')
    print("=" * 80)
    print("GOOGLE GEMINI CLI DATA EXTRACTION")
    print("=" * 80)
    print()

    print("🔍 Searching for Gemini CLI installations...")
    installations = find_gemini_installations()

    if not installations:
        print("❌ No Gemini CLI installations found!")
        return

    print(f"✅ Found {len(installations)} installation(s):")
    for inst in installations:
        print(f"   - {inst}")
    print()

    run_dir = None
    chats_dir = None
    used_ids = set()
    installation_stats = {}

    merged = 0
    best = {}
    orphaned = []

    stats_total = 0
    total_messages = 0
    with_thoughts = 0
    complete = 0
    jsonl_count = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal with_thoughts, complete, jsonl_count, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                'gemini', export_dir=export_dir
            )
        idx = stats_total
        msgs = conv.get('messages', [])
        total_messages += len(msgs)
        if any('thoughts' in m for m in msgs):
            with_thoughts += 1
        if any(m.get('role') == 'assistant' for m in msgs):
            complete += 1
        if conv.get('session_format') == 'jsonl':
            jsonl_count += 1
        inst = conv.get('installation')
        if inst:
            installation_stats[inst] = installation_stats.get(inst, 0) + 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        stats_total += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for installation in installations:
        print(f"📂 Processing: {installation}")

        session_files = find_all_gemini_sessions(installation)
        print(f"   Found {len(session_files)} session files")

        found = 0
        stubs = 0
        for session_file in session_files:
            conv = extract_gemini_session(session_file)
            if conv:
                conv['installation'] = str(installation)
                found += 1
                sid = conv.get('session_id')
                if not sid:
                    orphaned.append(conv)
                    continue
                prev = best.get(sid)
                if prev is None:
                    best[sid] = conv
                    continue
                merged += 1
                prev_msgs = len(prev['messages'])
                cur_msgs = len(conv['messages'])
                if cur_msgs > prev_msgs:
                    best[sid] = conv
                elif cur_msgs == prev_msgs:
                    if (conv.get('session_format') == 'jsonl'
                            and prev.get('session_format') != 'jsonl'):
                        best[sid] = conv
            else:
                stubs += 1

        if found:
            print(
                f"   ✅ {found} conversations "
                f"({stubs} info-only stubs skipped)"
            )
        else:
            print(
                f"   ⚠️  No conversations found "
                f"({stubs} info-only stubs skipped)"
            )

    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)

    if not (orphaned or best):
        print("No conversations found!")
        return

    for conv in orphaned:
        _stream_conv(conv)
    for conv in best.values():
        _stream_conv(conv)

    print(f"Total conversations: {stats_total:,}")
    print(f"Complete conversations: {complete:,}")
    print(f"Total messages: {total_messages:,}")
    print(f"With thoughts: {with_thoughts:,}")
    if merged:
        print(f"Duplicate session snapshots merged: {merged:,}")
    if jsonl_count:
        print(f"New-format (JSONL) conversations: {jsonl_count:,}")
    print()

    print("Breakdown by installation:")
    for inst, count in sorted(installation_stats.items(), key=lambda x: -x[1]):
        print(f"  {Path(inst).name:20} {count:5,} conversations")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('gemini', export_dir=export_dir)

    print(f"✅ Saved {stats_total} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
