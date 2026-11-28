#!/usr/bin/env python3
"""
Extract ALL pi coding-agent session data
Includes: messages, thinking/reasoning, tool calls + results, model/provider per turn,
token usage/cost, non-text content blocks, session events, timestamps, system prompt
and subagent sessions.
Auto-discovers pi installations on the device.

pi (and its forks omp, kimchi, veyyon; see extract_omp.py) stores each session as
JSONL under ~/.pi/agent/sessions/<encoded-cwd>/<timestamp>_<uuid>.jsonl. Every line is
an entry with id/parentId (a tree, because sessions can branch). By default the script
follows the parentId chain back from the last entry (the active branch); pass
--all-branches to export every leaf branch separately.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    iter_text_lossless,
    make_chats_run_dir,
    resolve_export_dir,
    write_chat_record,
)

SKIP_ROLES = {'bashExecution', 'branchSummary', 'compactionSummary', 'custom'}
SUBAGENT_SPAWN_TOOLS = {'task', 'subagent', 'agent', 'spawn'}
_JOB_NAME_RE = re.compile(r'job `([^`]+)`|<task-result id="([^"]+)"')


def find_installations(dir_names, env_var=None):
    """Find agent session roots, e.g. ~/.pi/agent/sessions and ~/.pi/sessions."""
    home = Path.home()
    roots = []
    for key in [env_var] + (['OMP_HOME', 'OMP_DATA_DIR'] if env_var == 'OMP_CODING_AGENT_DIR' else []):
        if key and os.environ.get(key):
            base = Path(os.environ[key])
            roots.extend([base / 'sessions', base / 'agent' / 'sessions'])
    for name in dir_names:
        roots.append(home / name / 'agent' / 'sessions')
        roots.append(home / name / 'sessions')
    seen = set()
    unique = []
    for r in roots:
        if r.exists():
            try:
                k = str(r.resolve()).lower()
            except OSError:
                k = str(r).lower()
            if k not in seen:
                seen.add(k)
                unique.append(r)
    return unique


def _parts(content):
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    return [p for p in content if isinstance(p, dict)] if isinstance(content, list) else []


def _text(content):
    if isinstance(content, str):
        return content
    parts = []
    for item in _parts(content):
        if isinstance(item, dict) and item.get('type') == 'text' and isinstance(item.get('text'), str):
            parts.append(item.get('text', ''))
    return '\n'.join(parts)


def _images(content):
    return sum(1 for item in _parts(content) if isinstance(item, dict) and item.get('type') == 'image')


def _has_non_text_blocks(content):
    return (
        isinstance(content, list)
        and any(isinstance(b, dict) and b.get('type') != 'text' for b in content)
    )


def _iso(ts):
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts / 1000, timezone.utc).isoformat().replace('+00:00', 'Z')
    return ts


def _parse_ts(ts):
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(ts / 1000 if ts > 1e12 else ts, tz=timezone.utc)
        except (ValueError, OSError):
            return None
    try:
        dt = datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def active_branch(entries, leaf_id=None):
    """Return the entries on the path root -> last entry (the active branch)."""
    by_id = {e['id']: e for e in entries if isinstance(e.get('id'), str)}
    if not by_id:
        return entries
    leaf = by_id.get(leaf_id) if leaf_id else next(e for e in reversed(entries) if isinstance(e.get('id'), str))
    chain, seen = [], set()
    cur = leaf
    while cur is not None and cur['id'] not in seen:
        seen.add(cur['id'])
        chain.append(cur)
        parent = cur.get('parentId')
        cur = by_id.get(parent) if isinstance(parent, str) else None
    chain.reverse()
    return chain


def convert_message(m, entry_ts):
    role = m.get('role')
    content = m.get('content')
    ts = _iso(m.get('timestamp')) or entry_ts

    if role in ('user', 'developer', 'system'):
        msg = {'role': 'user' if role == 'user' else 'system',
               'content': _text(content), 'timestamp': ts}
        if _images(content):
            msg['images'] = _images(content)
        if _has_non_text_blocks(content):
            msg['content_blocks'] = content
        if m.get('synthetic'):
            msg['synthetic'] = True
        if m.get('attribution') and m.get('attribution') != 'user':
            msg['attribution'] = m['attribution']
        return msg

    if role == 'assistant':
        text, thinking, tool_calls = [], [], []
        for item in _parts(content):
            if not isinstance(item, dict):
                continue
            t = item.get('type')
            if t == 'text' and isinstance(item.get('text'), str):
                text.append(item.get('text', ''))
            elif t == 'thinking':
                if isinstance(item.get('thinking'), str):
                    thinking.append(item['thinking'])
            elif t == 'redactedThinking':
                thinking.append('[redacted]')
            elif t == 'toolCall':
                args = item.get('arguments', item.get('args', {}))
                tool_calls.append({
                    'id': item.get('id') or item.get('toolCallId'),
                    'type': 'function',
                    'function': {
                        'name': item.get('name') or item.get('tool'),
                        'arguments': args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                })
        msg = {'role': 'assistant', 'content': '\n'.join(text), 'timestamp': ts,
               'model': m.get('model'), 'provider': m.get('provider'), 'api': m.get('api')}
        if m.get('upstreamModel'):
            msg['upstream_model'] = m['upstreamModel']
        if m.get('responseModel'):
            msg['upstream_model'] = m['responseModel']
        if thinking:
            joined = '\n'.join(thinking)
            msg['thinking'] = joined
            msg['reasoning'] = joined
        if tool_calls:
            msg['tool_calls'] = tool_calls
        if _has_non_text_blocks(content):
            msg['content_blocks'] = content
        if m.get('usage'):
            u = m['usage']
            usage_out = {k: u.get(k) for k in ('input', 'output', 'cacheRead', 'cacheWrite', 'totalTokens')}
            if u.get('cost') is not None:
                usage_out['cost'] = u.get('cost')
            msg['usage'] = usage_out
        if m.get('stopReason'):
            msg['stop_reason'] = m['stopReason']
        if m.get('errorMessage'):
            msg['error'] = m['errorMessage']
        return msg

    if role == 'toolResult':
        msg = {'role': 'tool', 'tool_call_id': m.get('toolCallId'), 'name': m.get('toolName'),
               'content': _text(content), 'is_error': bool(m.get('isError')), 'timestamp': ts}
        if _images(content):
            msg['images'] = _images(content)
        if _has_non_text_blocks(content):
            msg['content_blocks'] = content
        return msg

    return None


def _read_session(session_file, encoding=None):
    """Read only object records losslessly; malformed records do not discard the session."""
    entries = []
    try:
        for line in iter_text_lossless(session_file, encoding=encoding):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                entries.append(obj)
    except OSError:
        return []

    return entries


def _convert_session(entries, session_file, source, leaf_id=None,
                     parent_conv=None, subagent_info=None):
    header = next((e for e in entries if e.get('type') == 'session'), {})
    non_header = [e for e in entries if e.get('type') not in ('session', 'title')]
    branch = active_branch(non_header, leaf_id)
    branch_obj_ids = {id(x) for x in branch}
    other_branch_entries = [e for e in non_header if id(e) not in branch_obj_ids]

    messages, models, events = [], [], []
    system_prompt = tools = title = session_task = None
    init = {}
    current_model = current_provider = None
    total_in = total_out = total_cache_r = total_cache_w = 0
    total_cost = 0.0

    for e in branch:
        t = e.get('type')
        if t == 'message' and isinstance(e.get('message'), dict):
            if e['message'].get('role') in SKIP_ROLES:
                events.append(e)
                continue
            message = e['message']
            if message.get('role') == 'toolResult' and not message.get('toolCallId'):
                message = {**message, 'toolCallId': e.get('toolCallId')}
            msg = convert_message(message, e.get('timestamp'))
            if msg:
                if e.get('id') is not None:
                    msg['entry_id'] = e['id']
                if e.get('parentId') is not None:
                    msg['parent_entry_id'] = e['parentId']
                if msg['role'] == 'assistant':
                    msg['model'] = msg.get('model') or current_model
                    msg['provider'] = msg.get('provider') or current_provider
                    u = message.get('usage') or {}
                    total_in += u.get('input') or 0
                    total_out += u.get('output') or 0
                    total_cache_r += u.get('cacheRead') or 0
                    total_cache_w += u.get('cacheWrite') or 0
                    c = u.get('cost')
                    if isinstance(c, dict):
                        total_cost += c.get('total') or 0.0
                    elif isinstance(c, (int, float)):
                        total_cost += c
                messages.append(msg)
        elif t == 'model_change':
            mid = e.get('model') or '/'.join(x for x in (e.get('provider'), e.get('modelId')) if x)
            models.append(mid)
            current_model = e.get('model') or e.get('modelId')
            current_provider = e.get('provider')
            events.append(e)
        elif t == 'session_init':
            init = e
            system_prompt = e.get('systemPrompt') or system_prompt
            session_task = e.get('task') or session_task
            tools = e.get('tools') or tools
            events.append(e)
        elif t == 'custom_message':
            messages.append({
                'role': e.get('role') or 'system',
                'content': _text(e.get('content')),
                'timestamp': e.get('timestamp'),
                'custom': True,
                'custom_type': e.get('customType'),
                'display': e.get('display'),
                'details': e.get('details'),
                'attribution': e.get('attribution'),
            })
        elif t in ('compaction', 'branch_summary'):
            messages.append({
                'role': 'user',
                'content': e.get('summary') or e.get('text') or '',
                'timestamp': e.get('timestamp'),
                'event': t,
                'compaction_summary': t == 'compaction',
                'synthetic': True,
            })
        elif t in ('title_change', 'session_info'):
            title = e.get('title') or e.get('name') or title
            events.append(e)
        else:
            events.append(e)

    for e in entries:
        if e.get('type') == 'title' and e.get('title'):
            title = e['title']

    if not any(m['role'] == 'assistant' for m in messages):
        return None

    session_path = Path(session_file)
    conv = {
        'messages': messages,
        'source': source,
        'session_id': header.get('id') or session_path.stem,
        'branch_id': branch[-1].get('id') if branch else None,
        'project_path': header.get('cwd'),
        'name': title,
        'created_at': header.get('timestamp') or (messages[0].get('timestamp')),
        'models': sorted({m['model'] for m in messages if m.get('model')}),
        'model_changes': models,
        'source_file': str(session_file),
    }
    if header.get('parentSession'):
        conv['parent_session'] = header['parentSession']
    if session_path.parent.name[:4].isdigit() and '_' in session_path.parent.name:
        conv['subagent'] = True
        conv['agent'] = init.get('agent') or session_path.stem
    if parent_conv is not None and subagent_info is not None:
        conv['subagent'] = True
        conv['agent'] = init.get('agent') or subagent_info.get('subagent_name') or session_path.stem
        conv['parent_session'] = parent_conv['session_id']
        conv['subagent_call_number'] = subagent_info['subagent_call_number']
        conv['subagent_call_id'] = subagent_info['subagent_call_id']
        if subagent_info.get('subagent_name'):
            conv['subagent_name'] = subagent_info['subagent_name']
    if system_prompt:
        conv['system_prompt'] = system_prompt
    if session_task:
        conv['session_task'] = session_task
    if tools:
        conv['tools'] = tools
    if events:
        conv['events'] = events
    if other_branch_entries:
        conv['other_branch_entries'] = other_branch_entries
    if total_in or total_out or total_cost:
        conv['llm_call'] = {
            'total_input_tokens': total_in,
            'total_output_tokens': total_out,
            'total_cache_read_tokens': total_cache_r,
            'total_cache_write_tokens': total_cache_w,
            'total_cost': total_cost,
        }
    return conv


def extract_session(session_file, source):
    """Export the active branch, preserving the existing public API."""
    return _convert_session(_read_session(session_file), session_file, source)


def extract_sessions(session_file, source, all_branches=False,
                     parent_conv=None, subagent_info=None,
                     on_conversation=None):
    entries = _read_session(session_file)
    conversations = []

    def _emit(conv):
        if conv is None:
            return
        if on_conversation is not None:
            on_conversation(conv)
        else:
            conversations.append(conv)

    if not all_branches:
        _emit(_convert_session(
            entries, session_file, source,
            parent_conv=parent_conv, subagent_info=subagent_info,
        ))
        return conversations
    nodes = [e for e in entries if e.get('type') not in ('session', 'title') and isinstance(e.get('id'), str)]
    parents = {e['parentId'] for e in nodes if isinstance(e.get('parentId'), str)}
    leaves = [e['id'] for e in nodes if e['id'] not in parents] or [None]
    for leaf in leaves:
        _emit(_convert_session(
            entries, session_file, source, leaf,
            parent_conv=parent_conv, subagent_info=subagent_info,
        ))
    return conversations


def collect_subagent_calls(parent_entries):
    """Ordered subagent spawn calls in a parent session."""
    calls = []
    tool_call_order = []
    result_by_call_id = {}

    for entry in parent_entries:
        etype = entry.get('type')
        if etype == 'subagent_spawn':
            calls.append({
                'call_id': entry.get('id'),
                'timestamp': entry.get('timestamp'),
                'agent_ids': [entry.get('agentId') or entry.get('agentName')],
                'session_file': entry.get('sessionFile'),
            })
        elif etype == 'custom' and entry.get('customType') == 'tool_execution_start':
            data = entry.get('data') or {}
            if data.get('toolName') in SUBAGENT_SPAWN_TOOLS:
                tool_call_order.append((data.get('toolCallId'), entry.get('timestamp')))
        elif etype == 'message':
            msg = entry.get('message') or {}
            if msg.get('role') == 'assistant':
                for block in msg.get('content') or []:
                    if (isinstance(block, dict)
                            and block.get('type') == 'toolCall'
                            and block.get('name') in SUBAGENT_SPAWN_TOOLS):
                        tool_call_order.append((block.get('id'), entry.get('timestamp')))
            elif msg.get('role') == 'toolResult':
                tcid = msg.get('toolCallId')
                if tcid is not None and tcid not in result_by_call_id:
                    result_by_call_id[tcid] = _text(msg.get('content'))

    for tcid, ts in tool_call_order:
        if any(c['call_id'] == tcid for c in calls):
            continue
        result_text = result_by_call_id.get(tcid, '')
        agent_ids = []
        for m in _JOB_NAME_RE.finditer(result_text):
            name = m.group(1) or m.group(2)
            if name and name not in agent_ids:
                agent_ids.append(name)
        calls.append({
            'call_id': tcid,
            'timestamp': ts,
            'agent_ids': agent_ids,
        })

    calls.sort(key=lambda c: _parse_ts(c.get('timestamp')) or datetime.min.replace(tzinfo=timezone.utc))
    for i, c in enumerate(calls, 1):
        c['number'] = i
    return calls


def discover_child_sessions(parent_path):
    """Child subagent session files: <parent-stem>/<name>.jsonl."""
    child_dir = parent_path.parent / parent_path.stem
    if not child_dir.is_dir():
        return []
    return sorted(p for p in child_dir.glob('*.jsonl') if p.is_file())


def match_child_to_call(child_path, child_first_ts, calls):
    """Pick the spawn call a child session belongs to."""
    resolved = str(child_path.resolve())
    for c in calls:
        sf = c.get('session_file')
        if sf and str(Path(sf).resolve()) == resolved:
            return c
    for c in calls:
        if child_path.stem in (c.get('agent_ids') or []):
            return c
    best = None
    child_dt = _parse_ts(child_first_ts)
    for c in calls:
        cdt = _parse_ts(c.get('timestamp'))
        if cdt is None:
            continue
        if child_dt is None or cdt <= child_dt:
            best = c
    return best or (calls[0] if calls else None)


def _is_child_session(path, root):
    if path.parent == root or path.parent.parent == root:
        return False
    stem_file = path.parent.parent / (path.parent.name + '.jsonl')
    return stem_file.exists()


def extract_from_root(root, source, all_branches=False, on_conversation=None):
    """Extract all conversations under a root, linking child subagent sessions."""
    conversations = []
    root = Path(root)
    if not root.is_dir():
        return conversations

    def _emit(conv):
        if on_conversation is not None:
            on_conversation(conv)
        else:
            conversations.append(conv)

    seen_files = set()
    for path in sorted(root.rglob('*.jsonl')):
        if _is_child_session(path, root):
            continue
        key = str(path.resolve()).lower()
        if key in seen_files:
            continue
        seen_files.add(key)

        entries = _read_session(path)
        parent_convs = extract_sessions(path, source, all_branches=all_branches)
        for conv in parent_convs:
            _emit(conv)

        parent_ref = parent_convs[0] if parent_convs else None
        if parent_ref is None:
            header = next((e for e in entries if e.get('type') == 'session'), {})
            parent_ref = {'session_id': header.get('id') or path.stem}

        try:
            calls = collect_subagent_calls(entries)
        except Exception:
            calls = []

        child_paths = discover_child_sessions(path)
        referenced = []
        for c in calls:
            sf = c.get('session_file')
            if sf:
                p = Path(sf)
                if p.is_file() and p != path:
                    referenced.append(p)

        for cp in child_paths + referenced:
            ckey = str(cp.resolve()).lower()
            if ckey in seen_files:
                continue
            seen_files.add(ckey)

            child_entries = _read_session(cp)
            child_first_ts = next(
                (e.get('timestamp') for e in child_entries if e.get('timestamp')),
                None,
            )
            call = match_child_to_call(cp, child_first_ts, calls)
            subagent_info = {
                'subagent_call_number': call['number'] if call else 0,
                'subagent_call_id': (call or {}).get('call_id') or cp.stem,
                'subagent_name': cp.stem,
            }
            child_convs = extract_sessions(
                cp, source, all_branches=all_branches,
                parent_conv=parent_ref, subagent_info=subagent_info,
            )
            for conv in child_convs:
                _emit(conv)

    return conversations


def find_all_sessions(root):
    return sorted(Path(root).rglob('*.jsonl'))


def run(tool_label, source, dir_names, env_var, output_prefix,
        all_branches=False, extra_roots=None, no_auto=False, export_dir=None,
        readable_time=None):
    print("=" * 80)
    print(f"{tool_label.upper()} DATA EXTRACTION")
    print("=" * 80)
    print()

    print(f"🔍 Searching for {tool_label} installations...")
    installations = [] if no_auto else [(source, r) for r in find_installations(dir_names, env_var)]
    for item in (extra_roots or []):
        if isinstance(item, tuple):
            installations.append(item)
        else:
            installations.append((source, Path(item)))

    if not installations:
        print(f"❌ No {tool_label} installations found!")
        return []

    print(f"✅ Found {len(installations)} installation(s):")
    for inst_source, inst in installations:
        print(f"   - [{inst_source}] {inst}")
    print()

    resolved_export_dir = resolve_export_dir(output_prefix, export_dir)
    run_dir = None
    chats_dir = None
    used_ids = set()
    written = []
    current_installation = None

    stats_total = 0
    total_messages = 0
    tool_calls = 0
    with_reasoning = 0
    subagents = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal tool_calls, with_reasoning, subagents, total_bytes
        if current_installation is not None and 'installation' not in conv:
            conv['installation'] = current_installation
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                output_prefix, export_dir=resolved_export_dir,
                readable_time=readable_time,
            )
        idx = stats_total
        msgs = conv.get('messages', [])
        total_messages += len(msgs)
        tool_calls += sum(len(m.get('tool_calls', [])) for m in msgs)
        if any('reasoning' in m for m in msgs):
            with_reasoning += 1
        if conv.get('subagent'):
            subagents += 1
        record = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        written.append(record)
        _, chat_file, meta_file = record
        stats_total += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for inst_source, installation in installations:
        print(f"📂 Processing [{inst_source}]: {installation}")
        session_files = find_all_sessions(installation)
        print(f"   Found {len(session_files)} session files")
        before = stats_total
        current_installation = str(installation)
        extract_from_root(
            installation, inst_source,
            all_branches=all_branches, on_conversation=_stream_conv,
        )
        print(f"   ✅ {stats_total - before} conversations")

    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Total conversations: {stats_total:,}")
    if stats_total == 0:
        print("No conversations found!")
        return written

    print(f"Total messages: {total_messages:,}")
    print(f"Tool calls: {tool_calls:,}")
    print(f"With reasoning: {with_reasoning:,}")
    print(f"Subagent sessions: {subagents:,}")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir(
            output_prefix, export_dir=resolved_export_dir,
            readable_time=readable_time,
        )

    print(f"✅ Saved {stats_total} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")
    return written


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='*', help='optional pi sessions directory path(s)')
    p.add_argument('--no-auto', action='store_true', help='skip default-location auto-discovery')
    p.add_argument('--all-branches', action='store_true', help='export each leaf separately; default: active branch')
    p.add_argument('--export_dir', '--export-dir', default=None, help='export folder path (default: <cwd>/export/pi/)')
    args = p.parse_args()
    extra = [Path(x) for x in args.paths if Path(x).is_dir()]
    run(
        'pi', 'pi', ['.pi'], 'PI_CODING_AGENT_DIR', 'pi',
        all_branches=args.all_branches,
        extra_roots=extra,
        no_auto=args.no_auto,
        export_dir=args.export_dir,
    )


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
