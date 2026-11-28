#!/usr/bin/env python3
"""Extract OMP (plus kimchi & veyyon forks) sessions through the shared Pi parser; history is opt-in."""
import argparse
import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path

from extract_pi import find_installations, run
from extraction_helpers import (
    ensure_unicode_stdio,
    format_readable_time,
    make_chats_run_dir,
    read_text_lossless,
    resolve_export_dir,
    write_json_file,
)


_SAFE_AGENT_DB_TABLES = (
    'threads',
    'stage1_outputs',
    'jobs',
    'model_usage',
    'model_perf',
    'command_usage',
    'hint_usage',
    'settings',
    'meta',
    'clients',
    'client_usage',
    'schema_version',
)


def _open_snapshot(db):
    """Back up a live SQLite DB into a temp file on disk and return (conn, path).

    backup() copies under a read transaction, so the snapshot cannot mix an old
    main file with a rotated WAL. The caller owns the returned connection and
    temp path and must close/unlink both in a finally block.
    """
    fd, path = tempfile.mkstemp(prefix='omp_snapshot_', suffix='.db')
    os.close(fd)
    src = None
    snap = None
    try:
        src = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
        src.execute('PRAGMA busy_timeout=10000')
        snap = sqlite3.connect(path)
        src.backup(snap)
        snap.execute('PRAGMA query_only=ON')
        snap.row_factory = sqlite3.Row
    except BaseException:
        if snap is not None:
            snap.close()
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    else:
        return snap, path
    finally:
        if src is not None:
            src.close()


def _close_snapshot(snap, path):
    if snap is not None:
        snap.close()
    if path is not None:
        try:
            os.unlink(path)
        except OSError:
            pass


def extract_agent_metadata(roots):
    """Collect APPEND_SYSTEM.md, non-secret agent/rule definitions, and non-auth agent.db tables."""
    agent_dirs = []
    seen = set()
    for _, r in roots:
        cand = Path(r).parent
        try:
            k = str(cand.resolve()).lower()
        except OSError:
            k = str(cand).lower()
        if cand.is_dir() and k not in seen:
            seen.add(k)
            agent_dirs.append(cand)

    records = []
    for adir in agent_dirs:
        rec = {'agent_dir': str(adir)}
        append_sys = adir / 'APPEND_SYSTEM.md'
        if append_sys.is_file():
            try:
                rec['append_system_prompt'] = read_text_lossless(append_sys)
            except OSError:
                pass

        for sub_name in ('agents', 'rules'):
            sdir = adir / sub_name
            if sdir.is_dir():
                items = {}
                for fp in sorted(sdir.rglob('*')):
                    if fp.is_file() and fp.suffix.lower() in ('.md', '.txt', '.json', '.yml', '.yaml'):
                        if any(tok in fp.name.lower() for tok in ('secret', 'auth', 'token', 'key', 'env')):
                            continue
                        try:
                            items[str(fp.relative_to(sdir))] = read_text_lossless(fp)
                        except OSError:
                            pass
                if items:
                    rec[sub_name] = items

        db = adir / 'agent.db'
        if db.is_file():
            snap = path = None
            try:
                snap, path = _open_snapshot(db)
                tables = {
                    r[0] for r in snap.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                db_info = {'db_path': str(db), 'tables': {}}
                for tbl in _SAFE_AGENT_DB_TABLES:
                    if tbl in tables:
                        try:
                            db_info['tables'][tbl] = [
                                dict(row) for row in snap.execute(f'SELECT * FROM "{tbl}"')
                            ]
                        except sqlite3.Error:
                            pass
                if db_info['tables']:
                    rec['agent_db'] = db_info
            except (sqlite3.Error, OSError) as e:
                rec['agent_db_error'] = str(e)
            finally:
                _close_snapshot(snap, path)

        if len(rec) > 1:
            records.append(rec)
    return records


def find_omp_roots():
    """Find all omp, kimchi, and veyyon session roots on this device."""
    roots = []
    seen = set()

    def add(p, harness):
        try:
            key = str(p.resolve()).lower()
        except OSError:
            return
        if p.is_dir() and key not in seen:
            seen.add(key)
            roots.append((harness, p))

    for p in find_installations(['.omp'], 'OMP_CODING_AGENT_DIR'):
        add(p, 'omp')

    xdg = os.environ.get('XDG_CONFIG_HOME')
    kimchi_candidates = [Path.home() / '.config' / 'kimchi' / 'harness' / 'sessions']
    if xdg:
        kimchi_candidates.insert(0, Path(xdg) / 'kimchi' / 'harness' / 'sessions')
    for p in kimchi_candidates:
        add(p, 'kimchi')

    profiles = Path.home() / '.veyyon' / 'profiles'
    if profiles.is_dir():
        for profile in sorted(profiles.iterdir()):
            add(profile / 'agent' / 'sessions', 'veyyon')

    return roots


def extract_prompt_history(root, db_records=None):
    """Extract the standalone prompt history database (best effort).

    omp runs history.db in WAL mode. sqlite3.Connection.backup() copies under a
    read transaction, so the snapshot cannot mix an old main file with a rotated
    WAL. Live files are never written.
    """
    db = Path(root) / 'history.db'
    if not db.exists():
        return []
    rows = []
    snap = path = None
    try:
        snap, path = _open_snapshot(db)
        tables = [r[0] for r in snap.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        if 'history' in tables:
            for r in snap.execute('SELECT * FROM history'):
                rows.append(dict(r))
        if db_records is not None and tables:
            extra_tables = {}
            for tbl in tables:
                if tbl == 'history':
                    continue
                try:
                    extra_tables[tbl] = [dict(r) for r in snap.execute(f'SELECT * FROM "{tbl}"')]
                except sqlite3.Error:
                    pass
            db_records.append({
                'db_path': str(db),
                'tables': tables,
                'history_count': len(rows),
                'extra_tables': extra_tables,
            })
    except (sqlite3.Error, OSError) as e:
        print(f'   ⚠️  history.db unreadable: {e}')
    finally:
        _close_snapshot(snap, path)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='*', help='optional omp/kimchi/veyyon sessions directory path(s)')
    p.add_argument('--no-auto', action='store_true', help='skip default-location auto-discovery')
    p.add_argument('--all-branches', action='store_true')
    p.add_argument('--prompt-history', action='store_true', help='also export a read-only history snapshot separately')
    p.add_argument('--export_dir', '--export-dir', default=None, help='export folder path (default: <cwd>/export/omp/)')
    args = p.parse_args()

    roots = [] if args.no_auto else find_omp_roots()
    seen = {str(r.resolve()).lower() for _, r in roots}
    for arg in args.paths:
        path = Path(arg)
        if not path.is_dir():
            print(f'  Warning: path does not exist, skipping: {arg}')
            continue
        k = str(path.resolve()).lower()
        if k in seen:
            continue
        seen.add(k)
        s = str(path).lower()
        if '.veyyon' in s:
            harness = 'veyyon'
        elif '.kimchi' in s:
            harness = 'kimchi'
        else:
            harness = 'omp'
        roots.append((harness, path))

    export_dir = resolve_export_dir('omp', args.export_dir)
    run_stamp = format_readable_time()
    convs = run(
        'omp', 'omp', ['.omp'], 'OMP_CODING_AGENT_DIR', 'omp',
        all_branches=args.all_branches,
        extra_roots=roots,
        no_auto=True,
        export_dir=export_dir,
        readable_time=run_stamp,
    )

    agent_meta = extract_agent_metadata(roots)
    if agent_meta:
        run_dir = export_dir / run_stamp if convs else make_chats_run_dir('omp', export_dir=export_dir, readable_time=run_stamp)[0]
        meta_path = write_json_file(run_dir / 'db_metadata.json', {
            'source': 'omp',
            'agent_metadata': agent_meta,
        })
        print(f'Agent prompts & DB metadata: {meta_path}')

    if args.prompt_history:
        db_records = []
        history_dirs = []
        for _, r in roots:
            history_dirs.append(r.parent)
            if r.parent.name == 'agent':
                history_dirs.append(r.parent.parent)
        rows = [r for base in dict.fromkeys(history_dirs) for r in extract_prompt_history(base, db_records=db_records)]
        if rows:
            if convs:
                run_dir = export_dir / run_stamp
            else:
                run_dir, _ = make_chats_run_dir('omp', export_dir=export_dir, readable_time=run_stamp)
            path = write_json_file(run_dir / 'omp_prompt_history.json', rows)
            print(f'Prompt history rows: {len(rows)}; saved separately to {path}')
            if db_records:
                meta_path = write_json_file(run_dir / 'omp_prompt_history.metadata.json', {
                    'source': 'omp-history',
                    'databases': db_records,
                })
                print(f'Prompt history DB metadata: {meta_path}')


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
