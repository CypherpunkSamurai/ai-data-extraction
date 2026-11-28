#!/usr/bin/env python3
"""
Extract Qwen Code CLI chat data.

Qwen Code is a fork of the Gemini CLI, so its on-disk layout is very close
to the Gemini CLI's, with two formats under the config dir (~/.qwen):

  1. Legacy JSON — tmp/<project-hash>/chats/session-*.json  (whole-file dict
     with a top-level "messages" array; assistant messages use type "qwen").

  2. New JSONL   — projects/<project-name>/chats/<uuid>.jsonl.  A linear
     append-only tree of message nodes (uuid/parentUuid chain, no branching)
     with types user / assistant / tool_result / system. Each node carries a
     "message" dict of parts ({text, thought:true}, {functionCall}, ...),
     model/usage metadata, and tool_call results. Optional sibling
     <uuid>.runtime.json holds session runtime metadata (qwen_version,
     work_dir, hostname, started_at).

The two formats never overlap (observed: 54 legacy + 159 new = 213 unique
sessions). Conversations are deduplicated by session_id, system/telemetry
nodes are skipped (ui_telemetry alone is ~98% of the system stream), and
info-only stubs are reported rather than silently dropped.

Stdlib only — no third-party dependencies.
"""

import json
import os
import platform
from collections import Counter
from pathlib import Path


def find_qwen_installations():
    """Find all Qwen Code installation/config directories."""
    system = platform.system()
    home = Path.home()

    locations = []
    patterns = ['qwen', '.qwen']

    if system == "Darwin":
        base_dirs = [home, home / ".config"]
    elif system == "Linux":
        base_dirs = [home / ".qwen", home / ".config/qwen",
                     home / ".local/share/qwen", home]
    elif system == "Windows":
        base_dirs = [
            Path(os.environ.get('USERPROFILE', home)) / ".qwen",
            Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local')) / "qwen",
            home,
        ]
    else:
        base_dirs = [home / ".qwen", home / ".config", home]

    for base_dir in base_dirs:
        if not base_dir.exists():
            continue
        for pattern in patterns:
            qwen_dir = base_dir / pattern
            if qwen_dir.exists():
                locations.append(qwen_dir)

    return list(set(locations))


# ---------------------------------------------------------------------------
# Legacy JSON sessions (Gemini-CLI-compatible, assistant type "qwen")
# ---------------------------------------------------------------------------

def _normalize_parts(content):
    """Normalize message content (str or list of parts) to a plain string.

    Parts may be {"text": ...}, {"functionCall": ...}, {"functionResponse": ...}.
    """
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                if p.get('text'):
                    out.append(p['text'])
                elif 'functionCall' in p:
                    fc = p['functionCall'] or {}
                    out.append(f"[function_call: {fc.get('name', '?')} "
                               f"{json.dumps(fc.get('args') or {}, ensure_ascii=False)}]")
                elif 'functionResponse' in p:
                    out.append(json.dumps(p, ensure_ascii=False))
                else:
                    out.append(json.dumps(p, ensure_ascii=False))
            else:
                out.append(str(p))
        return '\n'.join(out)
    return str(content)


def _split_thought_parts(parts):
    """Split part-list into (plain_text, thoughts) joining text parts.

    Gemini/Qwen CLI mark reasoning parts with {"text": ..., "thought": true}.
    functionCall parts are intentionally NOT rendered into the plain text:
    the assistant branch captures them structurally into ``tool_calls``, so
    rendering them here too would double-represent each call.
    """
    plain, thoughts = [], []
    for p in parts:
        if isinstance(p, dict) and p.get('thought'):
            thoughts.append(p.get('text', ''))
        elif isinstance(p, dict) and p.get('text'):
            plain.append(p['text'])
        elif isinstance(p, dict) and 'functionCall' in p:
            continue  # captured structurally as tool_calls
        elif isinstance(p, dict):
            plain.append(json.dumps(p, ensure_ascii=False))
        else:
            plain.append(str(p))
    return '\n'.join(plain), '\n'.join(thoughts)


def extract_legacy_session(session_file):
    """Extract conversation from a legacy Qwen session JSON file."""
    try:
        from extraction_helpers import read_text_lossless
        data = json.loads(read_text_lossless(session_file))
    except (json.JSONDecodeError, OSError):
        return None

    if not isinstance(data, dict) or not data.get('messages'):
        return None

    messages = []
    session_lines = []
    for msg in data['messages']:
        if not isinstance(msg, dict):
            continue
        msg_type = msg.get('type')
        content = _normalize_parts(msg.get('content', ''))
        timestamp = msg.get('timestamp')

        if msg_type == 'user':
            messages.append({'role': 'user', 'content': content,
                             'timestamp': timestamp})
        elif msg_type in ('qwen', 'gemini', 'model'):
            normalized = {'role': 'assistant', 'content': content,
                          'timestamp': timestamp}
            if msg.get('model'):
                normalized['model'] = msg['model']
            if msg.get('thoughts'):
                normalized['thoughts'] = msg['thoughts']
            if msg.get('tokens'):
                normalized['tokens'] = msg['tokens']
            if msg.get('toolCalls'):
                normalized['tool_calls'] = msg['toolCalls']
            messages.append(normalized)
        elif msg_type == 'system':
            messages.append({
                'role': 'system',
                'content': content,
                'timestamp': timestamp,
                **({'subtype': msg['subtype']} if msg.get('subtype') else {}),
            })
        else:
            session_lines.append(msg)

    if not messages and not session_lines:
        return None

    conv = {
        'source': 'qwen-code',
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
    for extra_key, target_key in (
        ('systemInstruction', 'system_instruction'),
        ('systemPrompt', 'system_prompt'),
        ('model', 'model'),
        ('tools', 'tools'),
    ):
        if data.get(extra_key) is not None:
            conv[target_key] = data[extra_key]
    return conv


# ---------------------------------------------------------------------------
# New JSONL sessions (projects/<name>/chats/<uuid>.jsonl, linear node tree)
# ---------------------------------------------------------------------------

def _extract_message_node(node):
    """Convert one JSONL node dict -> normalized message or None (skip).

    Node types:
      user        -> role user; content from parts
      assistant   -> role assistant; text + thoughts split, functionCall
                     parts extracted as tool_calls, model/usage preserved
      tool_result -> role tool; tool_name + content from functionResponse
      system      -> skipped (telemetry / internal command plumbing)
    """
    node_type = node.get('type')
    message = node.get('message') or {}
    parts = message.get('parts') if isinstance(message, dict) else None
    timestamp = node.get('timestamp')

    if node_type == 'user':
        if not isinstance(parts, list) or not parts:
            return None
        content, _ = _split_thought_parts(parts)
        if not content:
            return None
        return {'role': 'user', 'content': content, 'timestamp': timestamp}

    if node_type == 'assistant':
        if not isinstance(parts, list):
            return None
        content, thoughts = _split_thought_parts(parts)
        tool_calls = []
        for p in parts:
            if isinstance(p, dict) and 'functionCall' in p:
                fc = p['functionCall'] or {}
                tool_calls.append({'id': fc.get('id'),
                                   'name': fc.get('name'),
                                   'args': fc.get('args')})
        if not content and not thoughts and not tool_calls:
            return None
        normalized = {'role': 'assistant', 'content': content,
                      'timestamp': timestamp}
        if thoughts:
            normalized['thoughts'] = thoughts
        if tool_calls:
            normalized['tool_calls'] = tool_calls
        if node.get('model'):
            normalized['model'] = node['model']
        usage = node.get('usageMetadata')
        if isinstance(usage, dict):
            normalized['usage'] = {k: v for k, v in usage.items()
                                   if isinstance(v, (int, float))}
        if node.get('contextWindowSize'):
            normalized['context_window_size'] = node['contextWindowSize']
        return normalized

    if node_type == 'tool_result':
        if not isinstance(parts, list):
            return None
        tool_name = None
        content = ''
        call_id = None
        for p in parts:
            if isinstance(p, dict) and 'functionResponse' in p:
                fr = p['functionResponse'] or {}
                tool_name = fr.get('name') or tool_name
                call_id = fr.get('id') or call_id
                resp = fr.get('response') or {}
                output = resp.get('output') if isinstance(resp, dict) else None
                if output is not None:
                    content = output
        tcr = node.get('toolCallResult') or {}
        if not content:
            content = tcr.get('resultDisplay') or ''
        # Both functionResponse.response.output and toolCallResult.resultDisplay
        # may be structured (dict/list — e.g. ansiOutput, task_execution,
        # plan_summary). Normalize to a string like every other branch.
        if content and not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if not content and not tool_name:
            return None
        normalized = {'role': 'tool', 'content': content,
                      'timestamp': timestamp}
        if tool_name:
            normalized['tool_name'] = tool_name
        if call_id:
            normalized['call_id'] = call_id
        if tcr.get('status'):
            normalized['status'] = tcr['status']
        return normalized

    if node_type == 'system':
        subtype = node.get('subtype')
        sys_parts = []
        if isinstance(parts, list):
            txt, _ = _split_thought_parts(parts)
            if txt.strip():
                sys_parts.append(txt.strip())
        elif isinstance(message, dict) and message.get('content'):
            mc = _normalize_parts(message.get('content'))
            if mc.strip():
                sys_parts.append(mc.strip())
        for k in ('content', 'systemPrompt', 'summary'):
            val = node.get(k)
            if isinstance(val, str) and val.strip():
                sys_parts.append(val.strip())
        sp = node.get('systemPayload')
        # Keep non-telemetry system prompts/commands as role='system' messages.
        if sys_parts or (subtype and subtype != 'ui_telemetry' and sp is not None):
            out = {
                'role': 'system',
                'content': '\n'.join(sys_parts) if sys_parts else json.dumps(sp, ensure_ascii=False),
                'timestamp': timestamp,
            }
            if subtype:
                out['subtype'] = subtype
            if sp is not None:
                out['system_payload'] = sp
            return out
        return None

    # Any other typed node with text/payload
    if isinstance(parts, list) and parts:
        txt, _ = _split_thought_parts(parts)
        if txt.strip():
            return {
                'role': str(node_type or 'unknown'),
                'content': txt,
                'timestamp': timestamp,
            }
    return None


def extract_project_session(jsonl_file):
    """Extract a conversation from a new-format projects/<name>/chats/<id>.jsonl.

    The file is a linear append-only chain of nodes; ordering by timestamp
    reproduces the conversation (0 observed branching).
    """
    nodes = []
    try:
        from extraction_helpers import iter_text_lossless
        for line in iter_text_lossless(jsonl_file):
            line = line.strip()
            if not line:
                continue
            try:
                node = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(node, dict) and node.get('uuid'):
                nodes.append(node)
    except OSError:
        return None

    if not nodes:
        return None

    nodes.sort(key=lambda n: (n.get('timestamp') or '', n.get('uuid') or ''))

    messages = []
    system_events = []
    for node in nodes:
        msg = _extract_message_node(node)
        if msg:
            if node.get('uuid'):
                msg['uuid'] = node['uuid']
            if node.get('parentUuid'):
                msg['parent_uuid'] = node['parentUuid']
            if node.get('agentId'):
                msg['agent_id'] = node['agentId']
            if node.get('isSidechain'):
                msg['is_sidechain'] = True
            messages.append(msg)
        if node.get('type') == 'system' or msg is None:
            system_events.append({
                k: v for k, v in node.items() if v is not None
            })

    if not messages and not system_events:
        return None

    # Annotate interrupted tool calls: an assistant tool_call whose id never
    # appears on a tool_result node has no recorded result (user aborted /
    # session ended mid-call). Stamp has_result so consumers can distinguish a
    # genuine interruption from an extraction gap (freebuff Bug 5 pattern).
    # Kept as an extra key on each tool call.
    result_ids = {m.get('call_id') for m in messages
                  if m.get('role') == 'tool' and m.get('call_id')}
    for m in messages:
        if m.get('role') == 'assistant':
            for tc in m.get('tool_calls', []):
                if isinstance(tc, dict) and tc.get('id'):
                    tc['has_result'] = tc['id'] in result_ids

    is_subagent = (
        jsonl_file.name.startswith('agent-')
        or 'subagents' in jsonl_file.parts
        or any(n.get('isSidechain') for n in nodes)
    )
    node_sid = next((n.get('sessionId') for n in nodes if n.get('sessionId')), None)
    session_id = jsonl_file.stem if is_subagent and node_sid != jsonl_file.stem else (node_sid or jsonl_file.stem)
    parent_session_id = (
        jsonl_file.parent.parent.name
        if jsonl_file.parent.name == 'subagents'
        else (node_sid if is_subagent and node_sid != session_id else None)
    )
    agent_id = (
        next((n.get('agentId') for n in nodes if n.get('agentId')), None)
        or (jsonl_file.stem[len('agent-'):] if jsonl_file.stem.startswith('agent-') else None)
    )
    git_branch = next((n.get('gitBranch') for n in nodes
                       if n.get('gitBranch')), None)
    cwd = next((n.get('cwd') for n in nodes if n.get('cwd')), None)
    start_time = nodes[0].get('timestamp')
    last_updated = nodes[-1].get('timestamp')

    conv = {
        'source': 'qwen-code',
        'session_format': 'jsonl',
        'messages': messages,
        'session_id': session_id,
        'cwd': cwd,
        'git_branch': git_branch,
        'start_time': start_time,
        'last_updated': last_updated,
        'source_file': str(jsonl_file),
    }
    if system_events:
        conv['system_events'] = system_events
    if is_subagent:
        conv['subagent'] = True
    if parent_session_id:
        conv['parent_session_id'] = parent_session_id
    if agent_id:
        conv['agent_id'] = agent_id

    # Optional runtime metadata: <uuid>.runtime.json
    runtime_file = jsonl_file.with_suffix('.runtime.json')
    if runtime_file.exists():
        try:
            from extraction_helpers import read_text_lossless
            rt = json.loads(read_text_lossless(runtime_file))
            for key in ('qwen_version', 'work_dir', 'hostname', 'started_at'):
                if rt.get(key):
                    conv[key] = rt[key]
        except (json.JSONDecodeError, OSError):
            pass

    return conv


def find_legacy_sessions(installation):
    """Find legacy tmp/<hash>/chats/session-*.json files."""
    tmp_dir = installation / 'tmp'
    if tmp_dir.exists():
        return sorted(tmp_dir.rglob('chats/session-*.json'))
    return []


def find_project_sessions(installation):
    """Find new-format projects/<name>/chats/*.jsonl files.

    Returns list of (jsonl_file, project_name). Note: <uuid>.runtime.json
    siblings end in .json, so the *.jsonl glob never matches them (they are
    attached separately via with_suffix in extract_project_session).
    """
    projects_dir = installation / 'projects'
    if projects_dir.exists():
        return [(jf, jf.parent.parent.name)
                for jf in sorted(projects_dir.rglob('*.jsonl'))]
    return []


def main():
    from extraction_helpers import (
        make_chats_run_dir,
        parse_export_dir_arg,
        write_chat_record,
    )
    export_dir = parse_export_dir_arg('qwen')
    print("=" * 80)
    print("QWEN CODE DATA EXTRACTION")
    print("=" * 80)
    print()

    installations = find_qwen_installations()
    if not installations:
        print("❌ No Qwen Code installations found!")
        return

    print(f"✅ Found {len(installations)} installation(s):")
    for inst in installations:
        print(f"   - {inst}")
    print()

    run_dir = None
    chats_dir = None
    used_ids = set()
    per_install = {}

    # Deduplicate by session_id across both formats (observed: no overlap,
    # but keep the guard for safety).
    merged = 0
    best = {}
    orphaned = []

    stats_total = 0
    total_messages = 0
    with_thoughts = 0
    complete = 0
    with_tools = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal with_thoughts, complete, with_tools
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                'qwen', export_dir=export_dir
            )
        idx = stats_total
        msgs = conv.get('messages', [])
        total_messages += len(msgs)
        if any('thoughts' in m for m in msgs):
            with_thoughts += 1
        if any(m.get('role') == 'assistant' for m in msgs):
            complete += 1
        if any(m.get('tool_calls') for m in msgs):
            with_tools += 1
        inst = conv.get('installation')
        if inst:
            per_install[inst] = per_install.get(inst, 0) + 1
        write_chat_record(chats_dir, conv, index=idx, used_ids=used_ids)
        stats_total += 1

    def _dedup_add(conv):
        nonlocal merged
        sid = conv.get('session_id')
        if not sid:
            orphaned.append(conv)
            return
        prev = best.get(sid)
        if prev is None:
            best[sid] = conv
            return
        merged += 1
        if len(conv['messages']) > len(prev['messages']):
            best[sid] = conv

    for installation in installations:
        print(f"📂 Processing: {installation}")

        found = 0
        stubs = 0
        formats = Counter()

        legacy = find_legacy_sessions(installation)
        projects = find_project_sessions(installation)
        print(f"   Legacy sessions (tmp/*/chats/session-*.json): {len(legacy)}")
        print(f"   Project sessions (projects/*/chats/*.jsonl): {len(projects)}")

        for session_file in legacy:
            conv = extract_legacy_session(session_file)
            if conv:
                conv['installation'] = str(installation)
                # Legacy sessions live under tmp/<project-hash>/chats/, so the
                # dir name is the project hash (not a readable project name).
                conv['project_hash'] = session_file.parent.parent.name
                found += 1
                formats[conv['session_format']] += 1
                _dedup_add(conv)
            else:
                stubs += 1

        for jsonl_file, project in projects:
            conv = extract_project_session(jsonl_file)
            if conv:
                conv['installation'] = str(installation)
                conv['project'] = project
                found += 1
                formats[conv['session_format']] += 1
                _dedup_add(conv)
            else:
                stubs += 1

        if found:
            print(f"   ✅ {found} conversations "
                  f"({stubs} stubs skipped) — {dict(formats)}")
        else:
            print(f"   ⚠️  No conversations found ({stubs} stubs skipped)")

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
    print(f"With tool calls: {with_tools:,}")
    if merged:
        print(f"Duplicate sessions merged: {merged:,}")
    print()

    print("Breakdown by installation:")
    for inst, count in sorted(per_install.items(), key=lambda x: -x[1]):
        print(f"  {Path(inst).name:20} {count:5,} conversations")
    print()

    # Save: per-chat JSON + metadata.json under <export_dir>/<readable_time>/chats/
    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('qwen', export_dir=export_dir)

    print(f"✅ Saved {stats_total} chat(s) to {chats_dir}")


if __name__ == '__main__':
    from extraction_helpers import ensure_unicode_stdio
    ensure_unicode_stdio()
    main()
