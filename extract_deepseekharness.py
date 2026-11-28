#!/usr/bin/env python3
"""
Extract ALL DeepSeek Harness (@deepseek-ai/dsh) conversation data.

Supports:
  - ~/.dsh/sessions/**/session.v4.jsonl.zstd (multi-frame Zstandard JSONL streams)
  - Uncompressed *.jsonl / *.json session logs under ~/.dsh/sessions and ~/.deepseek/sessions
  - ~/.dsh/storages/session_projcache/sessions/<session_id>.json and workspace.json
  - ~/.deepseek/tasks/runtime/ (threads/turns/items) and ~/.deepseek/tasks/tasks/

Outputs native per-chat JSON + companion .metadata.json under:
  <export_dir>/<readable_time>/chats/<chat_id>.json
  <export_dir>/<readable_time>/chats/<chat_id>.metadata.json
"""

import argparse
import io
import itertools
import json
import os
import platform
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from extraction_helpers import (
    _open_read_retry,
    ensure_unicode_stdio,
    iter_text_lossless,
    make_chats_run_dir,
    read_text_lossless,
    resolve_export_dir,
    write_chat_record,
    write_json_file,
)


def find_deepseek_roots():
    """Locate DeepSeek Harness (.dsh / .deepseek) root directories."""
    home = Path.home()
    system = platform.system()
    candidates = []

    for env_key in ('DSH_HOME', 'DEEPSEEK_HOME', 'DEEPSEEK_HARNESS_HOME'):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))

    candidates.extend([
        home / '.dsh',
        home / '.deepseek',
        home / '.config' / 'dsh',
        home / '.config' / 'deepseek',
        home / '.local' / 'share' / 'dsh',
        home / '.local' / 'share' / 'deepseek',
    ])

    if system == 'Windows':
        user_prof = Path(os.environ.get('USERPROFILE', home))
        roaming = Path(os.environ.get('APPDATA', home / 'AppData/Roaming'))
        local = Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local'))
        candidates.extend([
            user_prof / '.dsh',
            user_prof / '.deepseek',
            roaming / '@deepseek-ai' / 'dsh-desktop',
            local / 'dsh',
        ])
    elif system == 'Darwin':
        candidates.extend([
            home / 'Library/Application Support/dsh',
            home / 'Library/Application Support/@deepseek-ai/dsh-desktop',
        ])

    found = []
    seen = set()
    for p in candidates:
        if not p.is_dir():
            continue
        has_data = any(
            (p / sub).exists()
            for sub in ('sessions', 'storages', 'tasks', 'automations')
        )
        if not has_data:
            continue
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            found.append(p)
    return found


def decompress_zstd_bytes(raw):
    """Decompress single- or multi-frame Zstandard bytes to UTF-8 text."""
    try:
        import compression.zstd as czstd  # Python 3.14+ stdlib
        out = bytearray()
        pos = 0
        while pos < len(raw):
            dc = czstd.ZstdDecompressor()
            out.extend(dc.decompress(raw[pos:]))
            consumed = len(raw) - pos - len(dc.unused_data)
            if consumed <= 0:
                break
            pos += consumed
        return out.decode('utf-8', errors='replace')
    except ImportError:
        pass

    try:
        import zstandard as zstd
        dctx = zstd.ZstdDecompressor()
        out = bytearray()
        pos = 0
        while pos < len(raw):
            dc = dctx.decompressobj()
            out.extend(dc.decompress(raw[pos:]))
            consumed = len(raw) - pos - len(dc.unused_data)
            if consumed <= 0:
                break
            pos += consumed
        return out.decode('utf-8', errors='replace')
    except ImportError:
        pass

    zstd_cli = shutil.which('zstd')
    if zstd_cli:
        proc = subprocess.run(
            [zstd_cli, '-dc'],
            input=raw,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return proc.stdout.decode('utf-8', errors='replace')

    raise RuntimeError(
        'Cannot decompress .zstd session file: install `zstandard` or `zstd` CLI'
    )


def _iter_jsonl_events(path):
    """Yield parsed dict events from a plain or .zstd/.zst JSONL file.

    Plain files are streamed line by line. Zstd frames must be decompressed as
    a unit, but the decoded text is consumed through StringIO so no second
    ``splitlines`` list is materialized alongside it.
    """
    path = Path(path)
    if path.suffix.lower() in ('.zstd', '.zst'):
        with _open_read_retry(path) as fh:
            text = decompress_zstd_bytes(fh.read())
        lines = io.StringIO(text, newline=None)
    else:
        lines = iter_text_lossless(path)

    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            yield obj


def _read_jsonl_events(path, as_list=True):
    """Read a plain or .zstd/.zst JSONL file into parsed dict events.

    Returns a list by default for direct callers; pass ``as_list=False`` to get
    a generator that parses one event at a time instead.
    """
    stream = _iter_jsonl_events(path)
    if as_list:
        return list(stream)
    return stream


def _extract_text_from_blocks(content):
    """Extract text, reasoning, and tool calls from DSH content blocks."""
    if isinstance(content, str):
        return content, '', []
    if not isinstance(content, list):
        return '', '', []

    text_parts = []
    reasoning_parts = []
    tool_calls = []

    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get('type')
        if btype == 'text' and isinstance(block.get('text'), str):
            text_parts.append(block['text'])
        elif btype in ('reasoning', 'thinking'):
            rtxt = block.get('text') or block.get('thinking') or ''
            if rtxt:
                reasoning_parts.append(rtxt)
        elif btype in ('tool-call', 'tool_call', 'tool_use'):
            args = block.get('arguments', block.get('input'))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            tool_calls.append({
                'id': block.get('id') or block.get('callId'),
                'name': block.get('name'),
                'input': args,
                'has_result': False,
            })
        elif isinstance(block.get('text'), str):
            text_parts.append(block['text'])

    return '\n'.join(text_parts), '\n'.join(reasoning_parts), tool_calls


def _load_dsh_storage_metadata(root):
    """Load workspace.json and session_projcache/sessions/*.json from a DSH root."""
    storages = Path(root) / 'storages'
    ws_data = {}
    projcache = {}

    ws_file = storages / 'workspace.json'
    if ws_file.is_file():
        try:
            ws_data = json.loads(read_text_lossless(ws_file))
        except (json.JSONDecodeError, OSError):
            ws_data = {}

    pc_dir = storages / 'session_projcache' / 'sessions'
    if pc_dir.is_dir():
        for jf in sorted(pc_dir.glob('*.json')):
            try:
                obj = json.loads(read_text_lossless(jf))
                projcache[jf.stem] = obj
            except (json.JSONDecodeError, OSError):
                continue

    return ws_data, projcache


def parse_dsh_session_events(events, source_file=None, include_system=True,
                             include_events=False):
    """Parse DSH v4 (or compatible) event log lines into a native conversation dict."""
    if include_events:
        events = list(events)
    stream = iter(events)
    first = next(stream, None)
    if first is None:
        return None
    stream = itertools.chain((first,), stream)

    messages = []
    system_prompts = []
    developer_messages = []
    call_id_to_msg_idx = {}
    meta = {}
    titles = []
    models_seen = []
    sandbox_modes = []
    permission_presets = []
    approval_policies = []
    commands_run = []
    approvals = []
    jobs = {}
    session_id = None

    for ev in stream:
        etype = ev.get('type')
        data = ev.get('data') if isinstance(ev.get('data'), dict) else {}
        ts = ev.get('time')
        seq = ev.get('seq')

        if etype == 'session':
            session_id = ev.get('id') or data.get('id') or session_id
            meta['format_version'] = ev.get('version')
            meta['created_at'] = ev.get('createdAt')
            meta['cwd'] = ev.get('cwd')
            meta['is_seeded'] = ev.get('isSeeded')
            meta['delegation_depth'] = ev.get('delegationDepth')
            meta['agent_preset'] = ev.get('agentPreset')
            if ev.get('parentSessionId'):
                meta['parent_session_id'] = ev.get('parentSessionId')

        elif etype == 'session/title':
            t = data.get('title')
            if t:
                titles.append(t)

        elif etype in ('model/selection', 'request/context'):
            entry = {
                k: data.get(k)
                for k in ('provider', 'model', 'reasoningEffort', 'contextWindow')
                if data.get(k) is not None
            }
            if entry:
                models_seen.append(entry)

        elif etype == 'sandbox/mode' and data.get('mode'):
            sandbox_modes.append(data['mode'])

        elif etype == 'permission/preset' and data.get('preset'):
            permission_presets.append(data['preset'])

        elif etype == 'approval/policy' and data.get('policy'):
            approval_policies.append(data['policy'])

        elif etype == 'system/message':
            msg_obj = data.get('message') or data
            txt, _, _ = _extract_text_from_blocks(msg_obj.get('content'))
            rec = {'turn': data.get('turn'), 'step': data.get('step'), 'seq': seq, 'time': ts, 'content': txt}
            system_prompts.append(rec)
            if include_system and txt:
                messages.append({
                    'role': 'system',
                    'content': txt,
                    'turn': data.get('turn'),
                    'step': data.get('step'),
                    'seq': seq,
                    'timestamp': ts,
                })

        elif etype == 'developer/message':
            msg_obj = data.get('message') or data
            dev_rec = {'turn': data.get('turn'), 'step': data.get('step'), 'seq': seq, 'message': msg_obj}
            developer_messages.append(dev_rec)
            if include_system:
                txt, _, _ = _extract_text_from_blocks(msg_obj.get('content'))
                messages.append({
                    'role': 'developer',
                    'content': txt or json.dumps(msg_obj.get('content') or msg_obj, ensure_ascii=False),
                    'content_blocks': msg_obj.get('content'),
                    'source': msg_obj.get('source'),
                    'turn': data.get('turn'),
                    'step': data.get('step'),
                    'seq': seq,
                    'timestamp': ts,
                })

        elif etype == 'user/message':
            msg_obj = data.get('message') if isinstance(data.get('message'), dict) else data
            txt, _, _ = _extract_text_from_blocks(msg_obj.get('content'))
            msg = {
                'role': 'user',
                'content': txt,
                'timestamp': ts,
                'seq': seq,
            }
            if msg_obj.get('id'):
                msg['id'] = msg_obj['id']
            if msg_obj.get('source'):
                msg['source'] = msg_obj['source']
            if isinstance(msg_obj.get('content'), list):
                msg['content_blocks'] = msg_obj['content']
            messages.append(msg)

        elif etype == 'assistant/message':
            msg_obj = data.get('message') if isinstance(data.get('message'), dict) else data
            txt, reasoning, tool_calls = _extract_text_from_blocks(msg_obj.get('content'))
            src = msg_obj.get('source') or {}
            msg = {
                'role': 'assistant',
                'content': txt,
                'timestamp': ts,
                'seq': seq,
            }
            if msg_obj.get('id'):
                msg['id'] = msg_obj['id']
            if data.get('turn') is not None:
                msg['turn'] = data['turn']
            if data.get('step') is not None:
                msg['step'] = data['step']
            if reasoning:
                msg['reasoning'] = reasoning
            if src.get('model'):
                msg['model'] = src['model']
            if src.get('provider'):
                msg['provider'] = src['provider']
            if tool_calls:
                msg['tool_calls'] = tool_calls
                idx = len(messages)
                for tc in tool_calls:
                    if tc.get('id'):
                        call_id_to_msg_idx[tc['id']] = idx
            messages.append(msg)

        elif etype == 'tool/call':
            call_id = data.get('callId') or data.get('id')
            if call_id and call_id not in call_id_to_msg_idx:
                args = data.get('arguments')
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                idx = len(messages)
                messages.append({
                    'role': 'assistant',
                    'content': '',
                    'timestamp': ts,
                    'seq': seq,
                    'turn': data.get('turn'),
                    'step': data.get('step'),
                    'tool_calls': [{
                        'id': call_id,
                        'name': data.get('name'),
                        'input': args,
                        'has_result': False,
                    }],
                })
                call_id_to_msg_idx[call_id] = idx

        elif etype == 'tool/result':
            msg_obj = data.get('message') if isinstance(data.get('message'), dict) else data
            call_id = (
                msg_obj.get('toolCallId')
                or (msg_obj.get('source') or {}).get('callId')
                or data.get('callId')
            )
            txt, _, _ = _extract_text_from_blocks(msg_obj.get('content'))
            res_entry = {
                'tool_call_id': call_id,
                'output': txt,
                'is_error': bool(msg_obj.get('isError') or data.get('error')),
                'timestamp': ts,
                'seq': seq,
            }
            if data.get('error'):
                res_entry['error'] = data['error']
            if call_id and call_id in call_id_to_msg_idx:
                target = messages[call_id_to_msg_idx[call_id]]
                target.setdefault('tool_results', []).append(res_entry)
                for tc in target.get('tool_calls', []):
                    if tc.get('id') == call_id:
                        tc['has_result'] = True
            else:
                messages.append({
                    'role': 'tool',
                    'content': txt,
                    'tool_call_id': call_id,
                    'is_error': res_entry['is_error'],
                    'timestamp': ts,
                    'seq': seq,
                })

        elif etype in ('command/run', 'command/done'):
            commands_run.append({'type': etype, 'seq': seq, 'time': ts, **data})

        elif etype in ('approval/asked', 'approval/decided'):
            approvals.append({'type': etype, 'seq': seq, 'time': ts, **data})

        elif etype in ('job/registered', 'job/settled') and data.get('jobId'):
            jobs.setdefault(data['jobId'], {}).update({'seq': seq, 'time': ts, **data})

    if not session_id and source_file:
        session_id = Path(source_file).parent.name

    conv = {
        'session_id': session_id,
        'source': 'deepseek-harness',
        'source_file': str(source_file) if source_file else None,
        'title': titles[-1] if titles else None,
        'cwd': meta.get('cwd'),
        'created_at': meta.get('created_at'),
        'agent_preset': meta.get('agent_preset'),
        'delegation_depth': meta.get('delegation_depth'),
        'format_version': meta.get('format_version'),
        'messages': messages,
    }
    if meta.get('parent_session_id'):
        conv['parent_session_id'] = meta['parent_session_id']
    if meta.get('parent_session_id') or (meta.get('delegation_depth') or 0) > 0:
        conv['subagent'] = True
    if models_seen:
        conv['model'] = models_seen[-1].get('model')
        conv['provider'] = models_seen[-1].get('provider')
        conv['model_history'] = models_seen
    if sandbox_modes:
        conv['sandbox_mode'] = sandbox_modes[-1]
    if permission_presets:
        conv['permission_preset'] = permission_presets[-1]
    if approval_policies:
        conv['approval_policy'] = approval_policies[-1]
    if system_prompts:
        conv['system_prompts'] = system_prompts
    if developer_messages:
        conv['developer_messages'] = developer_messages
    if commands_run:
        conv['commands'] = commands_run
    if approvals:
        conv['approvals'] = approvals
    if jobs:
        conv['jobs'] = list(jobs.values())
    if include_events:
        conv['events'] = events
    return conv


def _enrich_with_projcache(conv, ws_data, projcache):
    """Attach DSH workspace.json and session_projcache metadata to conversation."""
    sid = conv.get('session_id')
    if sid and sid in projcache:
        pc = projcache[sid]
        rec = pc.get('record') or {}
        rows = rec.get('rows') or {}
        slim_rows = {
            k: (v.get('val') if isinstance(v, dict) and 'val' in v else v)
            for k, v in rows.items()
        }
        conv['projcache_metadata'] = {
            'version': pc.get('version'),
            'identity': rec.get('identity'),
            'rows': slim_rows,
        }
        if not conv.get('title'):
            t_val = slim_rows.get('title')
            if isinstance(t_val, dict):
                conv['title'] = t_val.get('title')
            elif isinstance(t_val, str):
                conv['title'] = t_val
        if not conv.get('model') and isinstance(slim_rows.get('modelSelection'), dict):
            conv['model'] = slim_rows['modelSelection'].get('model')
            conv['provider'] = slim_rows['modelSelection'].get('provider')

    if isinstance(ws_data, dict):
        glb = ws_data.get('global') or {}
        if sid:
            if sid in (glb.get('archivedSessionIds') or []):
                conv['archived'] = True
            if sid in (glb.get('pinnedSessionIds') or []):
                conv['pinned'] = True
        workspaces = ((ws_data.get('tables') or {}).get('workspaces') or {})
        for wid, winfo in workspaces.items():
            if sid and sid in (winfo.get('sessionIds') or []):
                conv['workspace'] = {
                    'id': wid,
                    'title': winfo.get('title'),
                    'path': winfo.get('path'),
                    'created_at': winfo.get('createdAt'),
                    'updated_at': winfo.get('updatedAt'),
                }
                break


def _extract_tasks_runtime(runtime_dir, on_conversation=None):
    """Extract conversations from ~/.deepseek/tasks/runtime/{threads,turns,items} if present."""
    rdir = Path(runtime_dir)
    threads_dir = rdir / 'threads'
    turns_dir = rdir / 'turns'
    items_dir = rdir / 'items'
    convs = []
    if not threads_dir.is_dir():
        return convs

    turns_by_thread = defaultdict(list)
    if turns_dir.is_dir():
        for tf in sorted(turns_dir.rglob('*.json')):
            try:
                t = json.loads(read_text_lossless(tf))
                tid = t.get('threadId') or t.get('thread_id')
                if tid:
                    turns_by_thread[tid].append(t)
            except (json.JSONDecodeError, OSError):
                continue

    items_by_thread = defaultdict(list)
    if items_dir.is_dir():
        for itf in sorted(items_dir.rglob('*.json')):
            try:
                it = json.loads(read_text_lossless(itf))
                tid = it.get('threadId') or it.get('thread_id')
                if tid:
                    items_by_thread[tid].append(it)
            except (json.JSONDecodeError, OSError):
                continue

    for thf in sorted(threads_dir.rglob('*.json')):
        try:
            th = json.loads(read_text_lossless(thf))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(th, dict):
            continue
        tid = th.get('id') or thf.stem
        msgs = []
        for item in items_by_thread.get(tid, []):
            role = item.get('role') or ('user' if item.get('type') == 'user' else 'assistant')
            content = item.get('content')
            if isinstance(content, list):
                txt, reasoning, tcs = _extract_text_from_blocks(content)
            else:
                txt = content if isinstance(content, str) else json.dumps(content or '')
                reasoning, tcs = '', []
            m = {'role': role, 'content': txt}
            if reasoning:
                m['reasoning'] = reasoning
            if tcs:
                m['tool_calls'] = tcs
            msgs.append(m)
        if msgs or turns_by_thread.get(tid):
            conv = {
                'session_id': tid,
                'source': 'deepseek-tasks-runtime',
                'source_file': str(thf),
                'title': th.get('title'),
                'created_at': th.get('createdAt'),
                'thread_metadata': th,
                'turns': turns_by_thread.get(tid, []),
                'messages': msgs,
            }
            if on_conversation is not None:
                on_conversation(conv)
            else:
                convs.append(conv)
    return convs


def extract_from_root(root, include_system=True, include_events=False,
                      extra_metadata=None, on_conversation=None):
    """Extract all sessions under one DeepSeek Harness root directory."""
    root = Path(root)
    conversations = []

    def _emit(conv):
        if on_conversation is not None:
            on_conversation(conv)
        else:
            conversations.append(conv)

    ws_data, projcache = _load_dsh_storage_metadata(root)

    if extra_metadata is not None and (ws_data or projcache):
        extra_metadata.append({
            'root': str(root),
            'workspaces': ws_data,
            'projcache_sessions': list(projcache.keys()),
        })

    session_files = []
    sessions_dir = root / 'sessions'
    if sessions_dir.is_dir():
        for pat in ('*.jsonl.zstd', '*.jsonl.zst', '*.jsonl'):
            session_files.extend(sorted(sessions_dir.rglob(pat)))

    # Deduplicate by resolved path in case globs overlap
    seen_files = set()
    for sf in session_files:
        key = str(sf.resolve()).lower()
        if key in seen_files:
            continue
        seen_files.add(key)
        try:
            events = _read_jsonl_events(sf, as_list=False)
            first = next(events, None)
            if first is None:
                continue
            events = itertools.chain((first,), events)
            if include_events:
                events = list(events)
            conv = parse_dsh_session_events(
                events,
                source_file=sf,
                include_system=include_system,
                include_events=include_events,
            )
            if conv:
                _enrich_with_projcache(conv, ws_data, projcache)
                _emit(conv)
        except Exception as e:
            print(f"  ⚠️  Error processing {sf}: {e}")

    runtime_dir = root / 'tasks' / 'runtime'
    if runtime_dir.is_dir():
        _extract_tasks_runtime(runtime_dir, on_conversation=_emit)

    return conversations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='*', help='optional .dsh / .deepseek directory path(s)')
    p.add_argument('--no-auto', action='store_true', help='skip default-location auto-discovery')
    p.add_argument('--include-system', action='store_true', default=True, help='include system/developer prompts in messages (default: True)')
    p.add_argument('--no-system', action='store_true', help='omit system/developer prompts from messages array (still saved in metadata)')
    p.add_argument('--events', action='store_true', help='preserve raw event timeline on each conversation')
    p.add_argument(
        '--export_dir', '--export-dir',
        default=None,
        help='Export folder path (default: <cwd>/export/deepseekharness/)',
    )
    args = p.parse_args()

    print('=' * 80)
    print('DEEPSEEK HARNESS (DSH) DATA EXTRACTION')
    print('=' * 80)
    print()

    roots = [] if args.no_auto else find_deepseek_roots()
    seen = {str(r.resolve()).lower() for r in roots}
    for arg in args.paths:
        rp = Path(arg)
        if not rp.exists():
            print(f"  Warning: path does not exist, skipping: {arg}")
            continue
        key = str(rp.resolve()).lower()
        if key not in seen:
            seen.add(key)
            roots.append(rp)

    if not roots:
        print('❌ No DeepSeek Harness installations found!')
        return

    print(f"✅ Found {len(roots)} installation(s):")
    for r in roots:
        print(f"   - {r}")
    print()

    export_dir = resolve_export_dir('deepseekharness', args.export_dir)
    storage_records = []
    run_dir = None
    chats_dir = None
    used_ids = set()
    stats_total = 0
    total_messages = 0
    with_tools = 0
    with_reasoning = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal with_tools, with_reasoning, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                'deepseekharness', export_dir=export_dir
            )
        idx = stats_total
        msgs = conv.get('messages', [])
        total_messages += len(msgs)
        if any(m.get('tool_calls') or m.get('tool_results') for m in msgs):
            with_tools += 1
        if any(m.get('reasoning') for m in msgs):
            with_reasoning += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        stats_total += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for r in roots:
        print(f"📂 Processing: {r}")
        before = stats_total
        extract_from_root(
            r,
            include_system=not args.no_system,
            include_events=args.events,
            extra_metadata=storage_records,
            on_conversation=_stream_conv,
        )
        print(f"   ✅ {stats_total - before} conversations")

    print()
    print('=' * 80)
    print(f"Total conversations: {stats_total:,}")
    if stats_total == 0:
        print('No conversations found!')
        return

    print(f"Total messages: {total_messages:,}")
    print(f"With tool calls: {with_tools:,}")
    print(f"With reasoning: {with_reasoning:,}")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir(
            'deepseekharness', export_dir=export_dir
        )

    print(f"✅ Saved {stats_total} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print('   Format: per-chat JSON + metadata.json')
    if storage_records:
        meta_path = write_json_file(
            run_dir / 'db_metadata.json',
            {'source': 'deepseek-harness', 'storages': storage_records},
        )
        print(f"   Storage metadata: {meta_path}")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
