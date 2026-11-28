#!/usr/bin/env python3
"""
Extract ALL Kilo Code data across CLI/TUI and IDE extensions.

Sources supported:
  1. Kilo Code CLI SQLite DB (~/.local/share/kilo/kilo.db or $KILO_DB) and state files:
     - Sessions, messages, parts (reasoning, text, tool calls/results, step markers)
     - Projects, project directories, workspaces, events, todos, kilo_board, kilo_board_message
     - Prompt history (~/.local/state/kilo/prompt-history.jsonl) and state config
  2. Kilo Code CLI legacy JSON storage (~/.local/share/kilo/storage/message) if present
  3. Kilo Code IDE extension (VS Code, Cursor, Windsurf, Antigravity, VSCodium, Trae, Kiro):
     - globalStorage/kilocode.kilo-code/tasks/<task_id>/{api_conversation_history.json,
       ui_messages.json, task_metadata.json}

Outputs native per-chat JSON + companion .metadata.json under:
  <export_dir>/<readable_time>/chats/<chat_id>.json
  <export_dir>/<readable_time>/chats/<chat_id>.metadata.json
"""

import argparse
import json
import os
import platform
import sqlite3
from collections import defaultdict
from pathlib import Path

from extract_opencode import (
    _assemble_parts,
    _extract_message_fields,
    _safe_json_loads,
    extract_cli_conversations,
    extract_directory_from_content,
    extract_project_id_from_content,
)
from extraction_helpers import (
    ensure_unicode_stdio,
    make_chats_run_dir,
    read_text_lossless,
    resolve_export_dir,
    write_chat_record,
    write_json_file,
)


def _ide_global_storage_dirs():
    """Return existing IDE globalStorage directories across platforms."""
    home = Path.home()
    system = platform.system()
    candidates = []
    ide_names = [
        'Code', 'Code - Insiders', 'Cursor', 'Windsurf', 'VSCodium',
        'Trae', 'Antigravity', 'Antigravity IDE', 'Kiro', 'Positron',
    ]

    if system == 'Darwin':
        base = home / 'Library/Application Support'
        for name in ide_names:
            candidates.append(base / name / 'User/globalStorage')
    elif system == 'Windows':
        appdata = Path(os.environ.get('APPDATA', home / 'AppData/Roaming'))
        for name in ide_names:
            candidates.append(appdata / name / 'User/globalStorage')
    else:
        cfg = Path(os.environ.get('XDG_CONFIG_HOME', home / '.config'))
        for name in ide_names:
            candidates.append(cfg / name / 'User/globalStorage')

    candidates.extend([
        home / '.vscode-server/data/User/globalStorage',
        home / '.vscode-remote/data/User/globalStorage',
    ])
    return [d for d in candidates if d.is_dir()]


def find_kilocode_installations():
    """Find all Kilo Code CLI SQLite, JSON storage, state, and IDE extension sources."""
    home = Path.home()
    system = platform.system()
    locations = []
    seen = set()

    def _add(kind, path):
        if not path.exists():
            return
        try:
            key = (kind, str(path.resolve()).lower())
        except OSError:
            key = (kind, str(path).lower())
        if key not in seen:
            seen.add(key)
            locations.append((kind, path))

    env_db = os.environ.get('KILO_DB')
    if env_db:
        _add('sqlite', Path(env_db))

    data_roots = [home / '.local/share/kilo']
    if os.environ.get('XDG_DATA_HOME'):
        data_roots.insert(0, Path(os.environ['XDG_DATA_HOME']) / 'kilo')
    if system == 'Darwin':
        data_roots.append(home / 'Library/Application Support/kilo')
    elif system == 'Windows':
        local = Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local'))
        roaming = Path(os.environ.get('APPDATA', home / 'AppData/Roaming'))
        data_roots.extend([local / 'kilo', roaming / 'kilo'])

    for root in data_roots:
        if (root / 'storage' / 'message').is_dir():
            _add('cli-json', root)
        db = root / 'kilo.db'
        if db.is_file() and db.stat().st_size > 0:
            _add('sqlite', db)

    state_roots = [home / '.local/state/kilo']
    if os.environ.get('XDG_STATE_HOME'):
        state_roots.insert(0, Path(os.environ['XDG_STATE_HOME']) / 'kilo')
    for sroot in state_roots:
        if sroot.is_dir():
            _add('cli-state', sroot)

    for gs in _ide_global_storage_dirs():
        for ext_dir in sorted(gs.glob('kilocode*')):
            if ext_dir.is_dir() and ((ext_dir / 'tasks').is_dir() or (ext_dir / 'settings').is_dir()):
                _add('extension', ext_dir)

    return locations


def _load_cli_state(state_dir):
    """Load prompt history and state JSON config from ~/.local/state/kilo."""
    sdir = Path(state_dir)
    info = {'state_dir': str(sdir)}

    ph = sdir / 'prompt-history.jsonl'
    if ph.is_file():
        prompts = []
        for line in read_text_lossless(ph).splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                prompts.append(json.loads(s))
            except json.JSONDecodeError:
                prompts.append({'raw': s})
        if prompts:
            info['prompt_history'] = prompts

    for fname in ('model.json', 'kv.json', 'session.json'):
        fp = sdir / fname
        if fp.is_file():
            try:
                info[fname[:-5]] = json.loads(read_text_lossless(fp))
            except (json.JSONDecodeError, OSError):
                pass
    return info


def extract_kilo_sqlite(db_path, include_events=False, raw_parts=False,
                        db_records=None, on_conversation=None):
    """Extract conversations and Kilo tables from kilo.db SQLite database."""
    conversations = []
    db_path = Path(db_path)
    if not db_path.is_file():
        return conversations

    conn = None
    try:
        conn = sqlite3.connect(
            db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=10.0
        )
        conn.execute('PRAGMA busy_timeout=10000')
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        tables = {
            r['name'] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        project_map = {}
        if 'project' in tables:
            pcols = [r['name'] for r in cur.execute('PRAGMA table_info(project)').fetchall()]
            if 'id' in pcols:
                for row in cur.execute(f"SELECT {', '.join(pcols)} FROM project"):
                    d = dict(row)
                    project_map[d['id']] = d

        project_dirs = defaultdict(list)
        if 'project_directory' in tables:
            for row in cur.execute('SELECT * FROM project_directory'):
                d = dict(row)
                if d.get('project_id'):
                    project_dirs[d['project_id']].append(d)

        workspace_rows = []
        if 'workspace' in tables:
            workspace_rows = [dict(r) for r in cur.execute('SELECT * FROM workspace')]

        todos_by_session = defaultdict(list)
        if 'todo' in tables:
            for row in cur.execute('SELECT * FROM todo ORDER BY session_id, position'):
                d = dict(row)
                if d.get('session_id'):
                    todos_by_session[d['session_id']].append(d)

        boards_by_session = {}
        if 'kilo_board' in tables:
            for row in cur.execute('SELECT * FROM kilo_board'):
                d = dict(row)
                rsid = d.get('root_session_id')
                if rsid:
                    boards_by_session[rsid] = d

        board_msgs_by_board = defaultdict(list)
        if 'kilo_board_message' in tables:
            for row in cur.execute('SELECT * FROM kilo_board_message ORDER BY seq'):
                d = dict(row)
                bid = d.get('board_root_session_id')
                if bid:
                    board_msgs_by_board[bid].append(d)

        inputs_by_session = defaultdict(list)
        if 'session_input' in tables:
            for row in cur.execute('SELECT * FROM session_input ORDER BY time_created'):
                d = dict(row)
                if d.get('session_id'):
                    inputs_by_session[d['session_id']].append(d)

        if 'session' not in tables or 'message' not in tables:
            if db_records is not None:
                db_records.append({
                    'db_path': str(db_path),
                    'tables': sorted(tables),
                    'projects': project_map,
                    'workspaces': workspace_rows,
                })
            return conversations

        ses_cols = [r['name'] for r in cur.execute('PRAGMA table_info(session)').fetchall()]
        order_col = 'time_created' if 'time_created' in ses_cols else 'rowid'
        sessions = cur.execute(
            f"SELECT {', '.join(ses_cols)} FROM session ORDER BY {order_col}"
        ).fetchall()

        part_cols = (
            {r['name'] for r in cur.execute('PRAGMA table_info(part)').fetchall()}
            if 'part' in tables else set()
        )
        part_has_time = 'time_created' in part_cols
        part_sql = (
            'SELECT id, message_id, time_created, data FROM part WHERE session_id = ?'
            if part_has_time else
            'SELECT id, message_id, data FROM part WHERE session_id = ?'
        )

        msg_cur = conn.cursor()
        ev_cur = conn.cursor() if (include_events and 'event' in tables) else None
        db_session_metas = []

        for s_row in sessions:
            s = dict(s_row)
            session_id = s.get('id')
            if not session_id:
                continue

            msg_cur.execute(
                'SELECT id, session_id, time_created, data '
                'FROM message WHERE session_id = ? ORDER BY time_created',
                (session_id,),
            )
            messages_raw = msg_cur.fetchall()
            if not messages_raw:
                continue

            parts_by_message = defaultdict(list)
            if 'part' in tables:
                msg_cur.execute(part_sql, (session_id,))
                parts_rows = msg_cur.fetchall()
                if part_has_time and len(parts_rows) > 1:
                    parts_rows.sort(key=lambda r: (r['time_created'] or 0))
                for p in parts_rows:
                    parts_by_message[p['message_id']].append(p)

            messages_out = []
            need_scan = not s.get('directory')
            all_content = []
            for mrow in messages_raw:
                try:
                    mdata = json.loads(mrow['data'])
                except (json.JSONDecodeError, TypeError):
                    continue
                message = _extract_message_fields(mdata)
                message['content'] = ''
                message['tool_calls'] = []
                message['tool_results'] = []
                message['reasoning'] = ''
                message['parts'] = []
                message.setdefault('id', mrow['id'])
                message.setdefault('session_id', mrow['session_id'])
                message.setdefault('timestamp', mrow['time_created'])

                parts_data = []
                for prow in parts_by_message.get(mrow['id'], []):
                    try:
                        pd = json.loads(prow['data'])
                        parts_data.append(pd)
                        if need_scan and isinstance(pd, dict) and pd.get('text'):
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

            pid = s.get('project_id')
            conv = {
                'messages': messages_out,
                'source': 'kilocode-cli-sqlite',
                'source_root': str(db_path),
                'session_id': session_id,
                'title': s.get('title') or None,
                'directory': s.get('directory') or None,
                'project_id': pid,
                'version': s.get('version'),
                'parent_session_id': s.get('parent_id'),
                'created_at': s.get('time_created'),
                'updated_at': s.get('time_updated'),
            }
            for opt in ('slug', 'share_url', 'agent', 'cost', 'workspace_id', 'path',
                        'time_compacting', 'time_archived'):
                if s.get(opt):
                    conv[opt] = s[opt]
            if s.get('model'):
                conv['model'] = _safe_json_loads(s['model'])
            if s.get('revert'):
                conv['revert'] = _safe_json_loads(s['revert'])
            if s.get('permission'):
                conv['permission'] = _safe_json_loads(s['permission'])
            if s.get('metadata'):
                md = _safe_json_loads(s['metadata'])
                if md:
                    conv['metadata'] = md
            if (s.get('summary_additions') is not None or s.get('summary_deletions') is not None
                    or s.get('summary_files') is not None or s.get('summary_diffs')):
                conv['summary'] = {
                    'additions': s.get('summary_additions'),
                    'deletions': s.get('summary_deletions'),
                    'files': s.get('summary_files'),
                }
                if s.get('summary_diffs'):
                    diffs = _safe_json_loads(s['summary_diffs'])
                    conv['summary']['diffs'] = diffs
                    conv['summary_diffs'] = diffs
            if any(s.get(k) for k in ('tokens_input', 'tokens_output', 'tokens_reasoning',
                                      'tokens_cache_read', 'tokens_cache_write')):
                conv['tokens'] = {
                    'input': s.get('tokens_input'),
                    'output': s.get('tokens_output'),
                    'reasoning': s.get('tokens_reasoning'),
                    'cache_read': s.get('tokens_cache_read'),
                    'cache_write': s.get('tokens_cache_write'),
                }

            if pid and pid in project_map:
                conv['project'] = project_map[pid]
            if pid and pid in project_dirs:
                conv['project_directories'] = project_dirs[pid]
            if session_id in todos_by_session:
                conv['todos'] = todos_by_session[session_id]
            if session_id in boards_by_session:
                conv['kilo_board'] = boards_by_session[session_id]
            if session_id in board_msgs_by_board:
                conv['kilo_board_messages'] = board_msgs_by_board[session_id]
            if session_id in inputs_by_session:
                conv['session_inputs'] = inputs_by_session[session_id]

            if not conv.get('directory'):
                joined = '\n'.join(all_content)
                conv['directory'] = extract_directory_from_content(joined)
                if not conv.get('project_id'):
                    conv['project_id'] = extract_project_id_from_content(joined)

            if ev_cur is not None:
                try:
                    evs = ev_cur.execute(
                        'SELECT type, seq, data FROM event WHERE aggregate_id = ? ORDER BY seq',
                        (session_id,),
                    ).fetchall()
                    if evs:
                        conv['events'] = [
                            {'type': e['type'], 'seq': e['seq'], 'data': _safe_json_loads(e['data'])}
                            for e in evs
                        ]
                except sqlite3.Error:
                    pass

            db_session_metas.append({k: v for k, v in conv.items() if k != 'messages'})
            if on_conversation is not None:
                on_conversation(conv)
            else:
                conversations.append(conv)

        if db_records is not None and (project_map or workspace_rows or db_session_metas):
            rec = {'db_path': str(db_path), 'tables': sorted(tables)}
            if project_map:
                rec['projects'] = project_map
            if project_dirs:
                rec['project_directories'] = dict(project_dirs)
            if workspace_rows:
                rec['workspaces'] = workspace_rows
            if db_session_metas:
                rec['sessions'] = db_session_metas
            db_records.append(rec)
    finally:
        if conn is not None:
            conn.close()

    return conversations


def _parse_extension_task(task_dir):
    """Parse one Kilo Code IDE extension task directory."""
    task_dir = Path(task_dir)
    api_file = task_dir / 'api_conversation_history.json'
    ui_file = task_dir / 'ui_messages.json'
    meta_file = task_dir / 'task_metadata.json'

    api_raw = []
    if api_file.is_file():
        try:
            api_raw = json.loads(read_text_lossless(api_file))
        except (json.JSONDecodeError, OSError):
            api_raw = []

    ui_raw = []
    if ui_file.is_file():
        try:
            ui_raw = json.loads(read_text_lossless(ui_file))
        except (json.JSONDecodeError, OSError):
            ui_raw = []

    task_meta = {}
    if meta_file.is_file():
        try:
            task_meta = json.loads(read_text_lossless(meta_file))
        except (json.JSONDecodeError, OSError):
            task_meta = {}

    messages = []
    call_id_to_msg_idx = {}

    if isinstance(api_raw, list):
        for entry in api_raw:
            if not isinstance(entry, dict):
                continue
            role = entry.get('role', 'user')
            content = entry.get('content')
            if isinstance(content, str):
                messages.append({'role': role, 'content': content})
                continue
            if not isinstance(content, list):
                continue

            text_parts = []
            reasoning_parts = []
            tool_uses = []
            orphan_results = []
            other_blocks = []

            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict):
                    bt = block.get('type')
                    if bt == 'text' and isinstance(block.get('text'), str):
                        text_parts.append(block['text'])
                    elif bt in ('reasoning', 'thinking'):
                        rt = block.get('text') or block.get('thinking') or ''
                        if rt:
                            reasoning_parts.append(rt)
                    elif bt == 'tool_use':
                        tool_uses.append({
                            'id': block.get('id'),
                            'name': block.get('name'),
                            'input': block.get('input'),
                            'has_result': False,
                        })
                    elif bt == 'tool_result':
                        cid = block.get('tool_use_id')
                        out_c = block.get('content')
                        if isinstance(out_c, list):
                            out_txt = '\n'.join(
                                x.get('text', '') for x in out_c if isinstance(x, dict)
                            )
                        else:
                            out_txt = out_c if isinstance(out_c, str) else json.dumps(out_c or '')
                        res = {
                            'tool_call_id': cid,
                            'content': out_txt,
                            'is_error': bool(block.get('is_error')),
                        }
                        if cid and cid in call_id_to_msg_idx:
                            target = messages[call_id_to_msg_idx[cid]]
                            target.setdefault('tool_results', []).append(res)
                            for tu in target.get('tool_calls', []):
                                if tu.get('id') == cid:
                                    tu['has_result'] = True
                        else:
                            orphan_results.append(res)
                    else:
                        other_blocks.append(block)

            if text_parts or reasoning_parts or tool_uses or other_blocks:
                msg = {
                    'role': role,
                    'content': '\n'.join(text_parts),
                }
                if reasoning_parts:
                    msg['reasoning'] = '\n'.join(reasoning_parts)
                if other_blocks:
                    msg['other_blocks'] = other_blocks
                if entry.get('model'):
                    msg['model'] = entry['model']
                if entry.get('ts') is not None:
                    msg['timestamp'] = entry['ts']
                if tool_uses:
                    msg['tool_calls'] = tool_uses
                    idx = len(messages)
                    for tu in tool_uses:
                        if tu.get('id'):
                            call_id_to_msg_idx[tu['id']] = idx
                messages.append(msg)
            elif orphan_results and not text_parts:
                messages.append({
                    'role': 'tool',
                    'content': '\n'.join(r['content'] for r in orphan_results),
                    'tool_results': orphan_results,
                })

    ui_summary = []
    first_ts = None
    last_ts = None
    api_costs = []
    if isinstance(ui_raw, list):
        for ue in ui_raw:
            if not isinstance(ue, dict):
                continue
            ts = ue.get('ts')
            if isinstance(ts, (int, float)):
                first_ts = ts if first_ts is None else min(first_ts, ts)
                last_ts = ts if last_ts is None else max(last_ts, ts)
            if ue.get('say') == 'api_req_started' and ue.get('text'):
                try:
                    api_costs.append(json.loads(ue['text']))
                except (json.JSONDecodeError, TypeError):
                    pass
            if not messages and ue.get('type') == 'say' and ue.get('say') in ('text', 'user_feedback', 'reasoning'):
                role = 'user' if ue.get('say') == 'user_feedback' else 'assistant'
                ui_summary.append({
                    'role': role,
                    'content': ue.get('text', ''),
                    'say': ue.get('say'),
                    'timestamp': ts,
                })

    if not messages and ui_summary:
        messages = ui_summary
    if not messages:
        return None

    title = None
    for m in messages:
        if m.get('role') == 'user' and m.get('content'):
            t = m['content'].replace('<task>', '').strip().splitlines()[0]
            title = t[:120]
            break

    conv = {
        'session_id': task_dir.name,
        'source': 'kilocode-extension',
        'source_root': str(task_dir.parent.parent),
        'title': title,
        'created_at': first_ts,
        'updated_at': last_ts,
        'messages': messages,
    }
    if task_meta:
        conv['task_metadata'] = task_meta
    if api_costs:
        conv['api_requests'] = api_costs
    return conv


def _extract_extension_metadata(ext_dir):
    """Collect custom modes prompts and non-secret extension metadata/settings."""
    ext_dir = Path(ext_dir)
    info = {'extension_dir': str(ext_dir)}

    cm_path = ext_dir / 'settings' / 'custom_modes.yaml'
    if cm_path.is_file():
        try:
            info['custom_modes_yaml'] = read_text_lossless(cm_path)
        except OSError:
            pass

    mcp_path = ext_dir / 'settings' / 'mcp_settings.json'
    if mcp_path.is_file():
        try:
            mcp_data = json.loads(read_text_lossless(mcp_path))
            # Strip environment maps and auth headers to avoid exporting API keys.
            if isinstance(mcp_data, dict) and isinstance(mcp_data.get('mcpServers'), dict):
                sanitized_servers = {}
                for sname, cfg in mcp_data['mcpServers'].items():
                    if isinstance(cfg, dict):
                        scfg = {
                            k: v for k, v in cfg.items()
                            if k not in ('env', 'headers', 'apiKey', 'token', 'secret')
                        }
                        if isinstance(cfg.get('env'), dict):
                            scfg['env_keys'] = sorted(cfg['env'].keys())
                        sanitized_servers[sname] = scfg
                    else:
                        sanitized_servers[sname] = cfg
                mcp_data = {**mcp_data, 'mcpServers': sanitized_servers}
            info['mcp_settings'] = mcp_data
        except (json.JSONDecodeError, OSError):
            pass

    vscdb = ext_dir.parent / 'state.vscdb'
    if vscdb.is_file():
        conn = None
        try:
            conn = sqlite3.connect(
                vscdb.resolve().as_uri() + '?mode=ro', uri=True, timeout=5.0
            )
            cur = conn.cursor()
            kv = {}
            for k, v in cur.execute(
                "SELECT key, value FROM ItemTable WHERE key LIKE 'kilocode%'"
            ).fetchall():
                if 'secret' in k.lower() or 'token' in k.lower() or 'apikey' in k.lower():
                    continue
                kv[k] = _safe_json_loads(v) if isinstance(v, (str, bytes)) else v
            if kv:
                info['state_vscdb_kilocode'] = kv
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    return info if len(info) > 1 else None


def extract_kilo_extension(ext_dir, on_conversation=None):
    """Extract all tasks under a Kilo Code extension globalStorage folder."""
    tasks_dir = Path(ext_dir) / 'tasks'
    convs = []
    if not tasks_dir.is_dir():
        return convs
    for td in sorted(tasks_dir.iterdir()):
        if not td.is_dir():
            continue
        conv = _parse_extension_task(td)
        if conv:
            if on_conversation is not None:
                on_conversation(conv)
            else:
                convs.append(conv)
    return convs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='*', help='optional kilo.db, kilo data dir, or extension globalStorage path(s)')
    p.add_argument('--no-auto', action='store_true', help='skip default-location auto-discovery')
    p.add_argument('--events', action='store_true', default=True, help='include Kilo CLI SQLite event rows per session (default: on)')
    p.add_argument('--no-events', dest='events', action='store_false', help='omit Kilo CLI SQLite event rows')
    p.add_argument('--raw-parts', action='store_true', help='preserve full raw SQLite part dicts')
    p.add_argument(
        '--export_dir', '--export-dir',
        default=None,
        help='Export folder path (default: <cwd>/export/kilocode/)',
    )
    args = p.parse_args()

    print('=' * 80)
    print('KILO CODE DATA EXTRACTION')
    print('=' * 80)
    print()

    installations = [] if args.no_auto else find_kilocode_installations()
    seen = set()
    for k, v in installations:
        try:
            seen.add((k, str(Path(v).resolve()).lower()))
        except OSError:
            seen.add((k, str(v).lower()))

    for arg in args.paths:
        ap = Path(arg)
        if not ap.exists():
            print(f"  Warning: path does not exist, skipping: {arg}")
            continue
        if ap.is_file() and ap.suffix == '.db':
            cand = ('sqlite', ap)
        elif (ap / 'kilo.db').is_file():
            cand = ('sqlite', ap / 'kilo.db')
        elif (ap / 'tasks').is_dir():
            cand = ('extension', ap)
        elif (ap / 'storage' / 'message').is_dir():
            cand = ('cli-json', ap)
        else:
            cand = ('extension', ap)
        key = (cand[0], str(cand[1].resolve()).lower())
        if key not in seen:
            seen.add(key)
            installations.append(cand)

    if not installations:
        print('❌ No Kilo Code installations found!')
        return

    print(f"✅ Found {len(installations)} source(s):")
    for kind, loc in installations:
        print(f"   - [{kind}] {loc}")
    print()

    export_dir = resolve_export_dir('kilocode', args.export_dir)
    run_dir = None
    chats_dir = None
    used_ids = set()
    db_records = []
    state_records = []
    extension_records = []

    stats_total = 0
    total_messages = 0
    with_tools = 0
    with_reasoning = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal with_tools, with_reasoning, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir('kilocode', export_dir=export_dir)
        idx = stats_total
        stats_total += 1
        msgs = conv.get('messages', [])
        total_messages += len(msgs)
        if any(m.get('tool_calls') or m.get('tool_results') for m in msgs):
            with_tools += 1
        if any(m.get('reasoning') for m in msgs):
            with_reasoning += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for kind, loc in installations:
        print(f"📂 Processing [{kind}]: {loc}")
        before = stats_total
        if kind == 'sqlite':
            extract_kilo_sqlite(
                loc,
                include_events=args.events,
                raw_parts=args.raw_parts,
                db_records=db_records,
                on_conversation=_stream_conv,
            )
            print(f"   ✅ {stats_total - before} conversations from SQLite")
        elif kind == 'cli-json':
            convs = extract_cli_conversations(loc, raw_parts=args.raw_parts)
            for c in convs:
                c['source'] = 'kilocode-cli'
                _stream_conv(c)
            print(f"   ✅ {stats_total - before} conversations from JSON storage")
        elif kind == 'extension':
            extract_kilo_extension(loc, on_conversation=_stream_conv)
            ext_meta = _extract_extension_metadata(loc)
            if ext_meta:
                extension_records.append(ext_meta)
            print(f"   ✅ {stats_total - before} tasks from IDE extension")
        elif kind == 'cli-state':
            st = _load_cli_state(loc)
            state_records.append(st)
            print(f"   ℹ️  Loaded Kilo CLI state ({len(st.get('prompt_history', []))} prompts)")

    print()
    print('=' * 80)
    print(f"Total conversations: {stats_total:,}")
    if stats_total == 0 and not db_records and not state_records and not extension_records:
        print('No conversations found!')
        return

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('kilocode', export_dir=export_dir)

    print(f"Total messages: {total_messages:,}")
    print(f"With tool calls: {with_tools:,}")
    print(f"With reasoning: {with_reasoning:,}")
    print()

    if chats_dir is not None and stats_total > 0:
        print(f"✅ Saved {stats_total} chat(s) to: {chats_dir}")
        print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
        print('   Format: per-chat JSON + metadata.json')

    if db_records or state_records or extension_records:
        meta_payload = {'source': 'kilocode'}
        if db_records:
            meta_payload['databases'] = db_records
        if state_records:
            meta_payload['cli_state'] = state_records
        if extension_records:
            meta_payload['extensions'] = extension_records
        meta_path = write_json_file(run_dir / 'db_metadata.json', meta_payload)
        print(f"   DB/State metadata: {meta_path}")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
