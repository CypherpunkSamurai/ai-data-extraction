#!/usr/bin/env python3
"""
Extract ALL Claude Code chat data from all projects
Includes: messages, code context, diffs, file references, thinking, tool results
Auto-discovers Claude Code installations on the device
"""

import io
import json
import os
import platform
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_exports,
)


def find_claude_installations():
    """Find all Claude Code installation directories"""
    system = platform.system()
    home = Path.home()

    locations = []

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

    claude_patterns = [
        'claude', 'claude-code', 'claude-local', 'claude-m2', 'claude-zai',
        '.claude', '.claude-code', '.claude-local', '.claude-m2', '.claude-zai',
    ]

    for base_dir in base_dirs:
        if not base_dir.exists():
            continue

        for pattern in claude_patterns:
            claude_dir = base_dir / pattern
            if claude_dir.exists():
                locations.append(claude_dir)

        for pattern in claude_patterns:
            home_dir = home / pattern
            if home_dir.exists():
                locations.append(home_dir)

    return list(set(locations))


def extract_claude_project_conversations(project_dir):
    """Extract conversations from a Claude project directory with full context"""
    conversations = []

    jsonl_files = []
    if (project_dir / 'projects').exists():
        for proj in (project_dir / 'projects').iterdir():
            if proj.is_dir():
                jsonl_files.extend(list(proj.rglob('*.jsonl')))
    else:
        jsonl_files = list(project_dir.rglob('*.jsonl'))

    # Keep both main session files and agent-* / subagents/agent-* traces,
    # deduplicated and ordered deterministically (parents before subagents).
    seen_files = {}
    for jf in jsonl_files:
        seen_files[str(jf)] = jf
    jsonl_files = sorted(
        seen_files.values(),
        key=lambda p: (
            1 if (p.name.startswith('agent-') or 'subagents' in p.parts) else 0,
            str(p),
        ),
    )

    def _attach_trace_meta(target_msg, obj):
        if obj.get('uuid'):
            target_msg['uuid'] = obj['uuid']
        if obj.get('parentUuid'):
            target_msg['parent_uuid'] = obj['parentUuid']
        if obj.get('isSidechain'):
            target_msg['is_sidechain'] = True
        if obj.get('isMeta'):
            target_msg['is_meta'] = True
        if obj.get('agentId'):
            target_msg['agent_id'] = obj['agentId']

    for jsonl_file in jsonl_files:
        try:
            messages = []
            system_events = []
            summaries = []
            custom_titles = []
            linked_subagent_ids = []
            is_subagent_file = (
                jsonl_file.name.startswith('agent-')
                or 'subagents' in jsonl_file.parts
            )
            session_id = jsonl_file.stem
            parent_session_id = (
                jsonl_file.parent.parent.name
                if jsonl_file.parent.name == 'subagents'
                else None
            )
            proj_parent = jsonl_file.parent
            if proj_parent.name == 'subagents':
                proj_parent = proj_parent.parent.parent
            project_path = None
            project_name = (
                proj_parent.name
                if proj_parent.name not in ('projects', '')
                else None
            )
            git_branch = None
            cli_version = None
            slug = None
            agent_id = (
                jsonl_file.stem[len('agent-'):]
                if jsonl_file.stem.startswith('agent-')
                else None
            )
            agent_meta = None
            meta_sidecar = jsonl_file.with_suffix('.meta.json')
            if meta_sidecar.exists():
                try:
                    agent_meta = json.loads(read_text_lossless(meta_sidecar))
                except Exception:
                    agent_meta = None
            is_sidechain = is_subagent_file

            with io.StringIO(read_text_lossless(jsonl_file)) as f:
                for line in f:
                    if not line.strip():
                        continue

                    try:
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            continue
                        msg_type = obj.get('type')

                        if obj.get('gitBranch') and not git_branch:
                            git_branch = obj['gitBranch']
                        if obj.get('version') and not cli_version:
                            cli_version = obj['version']
                        if obj.get('slug') and not slug:
                            slug = obj['slug']
                        if obj.get('cwd') and not project_path:
                            project_path = obj['cwd']
                        if obj.get('isSidechain'):
                            is_sidechain = True
                        if obj.get('agentId') and not agent_id:
                            agent_id = obj['agentId']
                        if is_subagent_file and obj.get('sessionId') and obj['sessionId'] != session_id:
                            parent_session_id = obj['sessionId']
                        tur = obj.get('toolUseResult')
                        if isinstance(tur, dict) and tur.get('agentId'):
                            aid = tur['agentId']
                            if aid not in linked_subagent_ids:
                                linked_subagent_ids.append(aid)

                        if msg_type == 'system':
                            sys_parts = []
                            for key in ('systemPrompt', 'content', 'summary'):
                                val = obj.get(key)
                                if isinstance(val, str) and val.strip():
                                    sys_parts.append(val.strip())
                            raw_msg = obj.get('message')
                            if isinstance(raw_msg, str) and raw_msg.strip():
                                sys_parts.append(raw_msg.strip())
                            elif isinstance(raw_msg, dict) and raw_msg.get('content'):
                                mc = raw_msg['content']
                                if isinstance(mc, str) and mc.strip():
                                    sys_parts.append(mc.strip())
                            if isinstance(obj.get('error'), (str, dict)):
                                err = obj['error']
                                sys_parts.append(
                                    err if isinstance(err, str)
                                    else json.dumps(err, ensure_ascii=False)
                                )

                            ev = {
                                k: v for k, v in obj.items()
                                if k not in ('type',) and v is not None
                            }
                            system_events.append(ev)

                            if sys_parts or obj.get('compactMetadata'):
                                sys_msg = {
                                    'role': 'system',
                                    'content': '\n'.join(sys_parts) if sys_parts else f"[{obj.get('subtype') or 'system'}]",
                                    'subtype': obj.get('subtype'),
                                    'timestamp': obj.get('timestamp'),
                                }
                                if obj.get('compactMetadata'):
                                    sys_msg['compact_metadata'] = obj['compactMetadata']
                                if obj.get('hookInfos'):
                                    sys_msg['hook_infos'] = obj['hookInfos']
                                if obj.get('toolUseID'):
                                    sys_msg['tool_use_id'] = obj['toolUseID']
                                _attach_trace_meta(sys_msg, obj)
                                messages.append(sys_msg)

                        elif msg_type == 'summary':
                            if obj.get('summary'):
                                summaries.append(obj['summary'])

                        elif msg_type == 'custom-title':
                            if obj.get('customTitle'):
                                custom_titles.append(obj['customTitle'])

                        elif msg_type == 'user':
                            message = obj.get('message', {})
                            content = message.get('content', '') if isinstance(message, dict) else ''

                            if isinstance(content, list):
                                text_parts = []
                                tool_result_blocks = []
                                other_items = []
                                for item in content:
                                    if not isinstance(item, dict):
                                        if isinstance(item, str):
                                            text_parts.append(item)
                                        else:
                                            other_items.append(item)
                                        continue
                                    if item.get('type') == 'tool_result':
                                        tool_result_blocks.append(item)
                                    elif item.get('type') == 'text':
                                        text_parts.append(item.get('text', ''))
                                    else:
                                        other_items.append(item)

                                if tool_result_blocks:
                                    name_map = {}
                                    by_id = {}
                                    last_asst = None
                                    for m in messages:
                                        if m.get('role') == 'assistant':
                                            last_asst = m
                                            for tu in (m.get('tool_uses') or []):
                                                if isinstance(tu, dict) and tu.get('id'):
                                                    name_map[tu['id']] = tu.get('name')
                                                    by_id.setdefault(tu['id'], m)

                                    entries = []
                                    for tr in tool_result_blocks:
                                        entry = {
                                            'tool_use_id': tr.get('tool_use_id'),
                                            'name': name_map.get(tr.get('tool_use_id')),
                                            'content': tr.get('content', ''),
                                            'is_error': bool(tr.get('is_error')),
                                        }
                                        if obj.get('toolUseResult') is not None:
                                            entry['toolUseResult'] = obj.get('toolUseResult')
                                        entries.append(entry)

                                    standalone = []
                                    for entry in entries:
                                        target = by_id.get(
                                            entry.get('tool_use_id'),
                                            last_asst,
                                        )
                                        if target is not None:
                                            target.setdefault('tool_results', []).append(entry)
                                        else:
                                            standalone.append(entry)

                                    for entry in standalone:
                                        tool_msg = {
                                            'role': 'tool',
                                            'tool_call_id': entry['tool_use_id'],
                                            'name': entry['name'],
                                            'content': entry['content'],
                                            'is_error': entry['is_error'],
                                            'timestamp': obj.get('timestamp'),
                                        }
                                        if 'toolUseResult' in entry:
                                            tool_msg['toolUseResult'] = entry['toolUseResult']
                                        _attach_trace_meta(tool_msg, obj)
                                        messages.append(tool_msg)

                                if text_parts or other_items:
                                    msg = {
                                        'role': 'user',
                                        'content': '\n'.join(text_parts),
                                        'timestamp': obj.get('timestamp'),
                                    }
                                    if other_items:
                                        msg['other_items'] = other_items
                                    if 'toolUse' in obj:
                                        msg['tool_use'] = obj['toolUse']
                                    _attach_trace_meta(msg, obj)
                                    messages.append(msg)

                            elif isinstance(content, str) and content:
                                msg = {
                                    'role': 'user',
                                    'content': content,
                                    'timestamp': obj.get('timestamp'),
                                }
                                if 'toolUse' in obj:
                                    msg['tool_use'] = obj['toolUse']
                                _attach_trace_meta(msg, obj)
                                messages.append(msg)

                            elif content:
                                msg = {
                                    'role': 'user',
                                    'content': json.dumps(content, ensure_ascii=False),
                                    'timestamp': obj.get('timestamp'),
                                }
                                if 'toolUse' in obj:
                                    msg['tool_use'] = obj['toolUse']
                                _attach_trace_meta(msg, obj)
                                messages.append(msg)

                            if 'cwd' in obj:
                                project_path = obj['cwd']

                        elif msg_type == 'assistant':
                            message = obj.get('message', {})
                            if not isinstance(message, dict):
                                continue
                            content = message.get('content', [])

                            text_parts = []
                            tool_uses = []
                            thinking_parts = []
                            other_items = []

                            if isinstance(content, list):
                                for item in content:
                                    if isinstance(item, dict):
                                        itype = item.get('type')
                                        if itype == 'text':
                                            text_parts.append(item.get('text', ''))
                                        elif itype == 'tool_use':
                                            tool_uses.append(item)
                                        elif itype == 'thinking':
                                            thinking_parts.append(
                                                item.get('thinking', '')
                                            )
                                        else:
                                            other_items.append(item)
                                    elif isinstance(item, str):
                                        text_parts.append(item)
                            elif isinstance(content, str):
                                text_parts.append(content)

                            full_text = '\n'.join(text_parts)
                            if full_text or tool_uses or thinking_parts or other_items:
                                msg = {
                                    'role': 'assistant',
                                    'content': full_text,
                                    'model': message.get('model'),
                                    'timestamp': obj.get('timestamp'),
                                }
                                if thinking_parts:
                                    msg['thinking'] = '\n'.join(thinking_parts)
                                    msg['reasoning'] = msg['thinking']
                                if tool_uses:
                                    msg['tool_uses'] = tool_uses
                                if other_items:
                                    msg['other_items'] = other_items
                                if message.get('usage'):
                                    msg['usage'] = message['usage']
                                if message.get('stop_reason') is not None:
                                    msg['stop_reason'] = message['stop_reason']
                                if message.get('id'):
                                    msg['message_id'] = message['id']
                                if obj.get('requestId'):
                                    msg['request_id'] = obj['requestId']
                                _attach_trace_meta(msg, obj)

                                messages.append(msg)

                        elif msg_type == 'tool_result':
                            tool_result = obj.get('toolResult', {})
                            if tool_result and messages:
                                if 'tool_results' not in messages[-1]:
                                    messages[-1]['tool_results'] = []
                                messages[-1]['tool_results'].append(tool_result)

                    except json.JSONDecodeError:
                        continue

            if messages or system_events:
                conv = {
                    'messages': messages,
                    'source': 'claude-code',
                    'session_id': session_id,
                    'project_path': project_path,
                    'project_name': project_name,
                    'source_file': str(jsonl_file),
                    'installation': str(project_dir),
                }
                if git_branch:
                    conv['git_branch'] = git_branch
                if cli_version:
                    conv['version'] = cli_version
                if slug:
                    conv['slug'] = slug
                if custom_titles:
                    conv['title'] = custom_titles[-1]
                    conv['custom_titles'] = custom_titles
                if summaries:
                    conv['summaries'] = summaries
                if system_events:
                    conv['system_events'] = system_events
                if is_subagent_file or is_sidechain:
                    conv['subagent'] = True
                if parent_session_id:
                    conv['parent_session_id'] = parent_session_id
                if agent_id:
                    conv['agent_id'] = agent_id
                if agent_meta:
                    conv['agent_meta'] = agent_meta
                if linked_subagent_ids:
                    conv['subagent_ids'] = linked_subagent_ids
                conversations.append(conv)

        except Exception as e:
            print(f"Error processing {jsonl_file}: {e}")
            continue

    return conversations


def main():
    export_dir = parse_export_dir_arg('claude_code')
    print("=" * 80)
    print("CLAUDE CODE COMPLETE DATA EXTRACTION")
    print("=" * 80)
    print()

    print("🔍 Searching for Claude Code installations...")
    installations = find_claude_installations()

    if not installations:
        print("❌ No Claude Code installations found!")
        return

    print(f"✅ Found {len(installations)} installation(s):")
    for inst in installations:
        print(f"   - {inst}")
    print()

    all_conversations = []
    installation_stats = {}

    for installation in installations:
        print(f"📂 Processing: {installation}")

        conversations = extract_claude_project_conversations(installation)

        if conversations:
            all_conversations.extend(conversations)
            installation_stats[str(installation)] = len(conversations)
            print(f"   ✅ {len(conversations)} conversations")
        else:
            print("   ⚠️  No conversations found")

    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Total conversations: {len(all_conversations):,}")

    if not all_conversations:
        print("No conversations found!")
        return

    total_messages = sum(len(c['messages']) for c in all_conversations)
    with_tools = sum(
        1 for c in all_conversations
        if any('tool_use' in m or 'tool_uses' in m or 'tool_results' in m
               for m in c['messages'])
    )
    complete = sum(
        1 for c in all_conversations
        if any(m['role'] == 'assistant' for m in c['messages'])
    )

    print(f"Complete conversations: {complete:,}")
    print(f"Total messages: {total_messages:,}")
    print(f"With tool use/diffs: {with_tools:,}")
    print()

    print("Breakdown by installation:")
    for inst, count in sorted(installation_stats.items(), key=lambda x: -x[1]):
        print(f"  {Path(inst).name:20} {count:5,} conversations")
    print()

    run_dir, chats_dir, written = write_chat_exports(
        all_conversations, 'claude_code', export_dir=export_dir
    )
    total_bytes = sum(cf.stat().st_size + mf.stat().st_size for _, cf, mf in written)
    print(f"✅ Saved {len(written)} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
