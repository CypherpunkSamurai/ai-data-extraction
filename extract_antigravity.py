#!/usr/bin/env python3
"""
Extract Google's Antigravity (Gemini 3) app conversations.

Antigravity stores conversation *bodies* encrypted at rest
(~/.gemini/antigravity/conversations/<uuid>.pb, AES w/ nonce prefix).
Rather than cracking AES, this script reuses Antigravity's own local
`language_server` HTTP API (which decrypts + deserializes the .pb files) —
the approach of https://github.com/Arlowen/antigravity-decryptor and
https://github.com/neo1027144-creator/antigravity-history.

Extraction sources, in order:
  1. Live LanguageServer API (if a server is running or can be launched):
     full step-by-step messages incl. thinking chains, code diffs, command
     outputs, timestamps, model info (ported step parser).
  2. Plaintext protobuf summary index (agyhub_summaries_proto.pb) fallback:
     title, message count, timestamps, workspace, git branch/remotes,
     agent/project UUIDs.
  3. Plaintext brain artifacts (markdown plans + metadata), annotations
     (*.pbtxt), project configs, and implicit-trace listings.

Encrypted bodies that cannot be fetched via the API are still recorded with
their file/size and a body_encrypted flag instead of being dropped.

Discovered layouts: ~/.gemini/antigravity/ (live), plus any sibling
antigravity-backup/ and antigravity-ide/ datastores.

Stdlib only — no third-party dependencies (urllib instead of requests,
no typer/rich).
"""

import json
import os
import platform
import re
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Minimal protobuf wire-format decoding (stdlib only, no protoc dependency)
# ---------------------------------------------------------------------------

def _pb_varint(data, i):
    """Decode a protobuf varint starting at index i -> (value, next_index)."""
    result = 0
    shift = 0
    n = len(data)
    while True:
        if i >= n:
            raise ValueError("varint truncated")
        b = data[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, i
        shift += 7
        if shift >= 64:
            raise ValueError("varint too long")


def _pb_fields(data):
    """Iterate protobuf fields -> (field_number, wire_type, value).

    wire_type 0 -> int value; wire_type 1/5 -> raw bytes (fixed); 2 -> bytes.
    """
    i = 0
    n = len(data)
    while i < n:
        tag, i = _pb_varint(data, i)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            v, i = _pb_varint(data, i)
            yield field, wire, v
        elif wire == 1:
            yield field, wire, data[i:i + 8]
            i += 8
        elif wire == 2:
            ln, i = _pb_varint(data, i)
            yield field, wire, data[i:i + ln]
            i += ln
        elif wire == 5:
            yield field, wire, data[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _pb_str(v):
    """Decode a length-delimited protobuf value as UTF-8 text."""
    try:
        # surrogateescape: protobuf fragments keep their raw bytes (no silent
        # U+FFFD substitution mid-pipeline); export sanitizes at write time.
        return v.decode('utf-8', errors='surrogateescape')
    except (AttributeError, UnicodeDecodeError):
        return ''


def _pb_timestamp(fields):
    """Decode a protobuf Timestamp message (seconds, nanos) -> ISO-8601 str."""
    seconds = None
    nanos = 0
    try:
        for f, w, v in fields:
            if f == 1 and w == 0:
                seconds = v
            elif f == 2 and w == 0:
                nanos = v
    except Exception:
        return None
    if seconds is None:
        return None
    try:
        dt = datetime.fromtimestamp(seconds + nanos / 1e9, tz=timezone.utc)
        return dt.isoformat().replace('+00:00', 'Z')
    except (OverflowError, OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

_DATASTORE_MARKERS = (
    'conversations',
    'implicit',
    'brain',
    'daemon',
    'agyhub_summaries_proto.pb',
    'jetbox_summaries_proto.pb',
    'conversation_summaries.db',
    'history.jsonl',
    'antigravity_state.pbtxt',
    'jetski_state.pbtxt',
    'config',
)


def classify_antigravity_surface(store_path):
    """Classify which Antigravity surface a datastore belongs to."""
    ag = Path(store_path)
    name = ag.name.lower()
    if 'backup' in name:
        return 'antigravity_backup'
    if (
        'cli' in name
        or 'jetski' in name
        or (ag / 'jetbox_summaries_proto.pb').exists()
        or (ag / 'jetski_state.pbtxt').exists()
        or (ag / 'conversation_summaries.db').exists()
    ):
        return 'agy_cli'
    if 'ide' in name or (ag / 'plugins').exists():
        return 'antigravity_ide'
    if name in ('antigravity', 'agy') or (ag / 'agyhub_summaries_proto.pb').exists():
        return 'antigravity_2.0'
    return 'antigravity'


def find_antigravity_datastores():
    """Find all Antigravity datastores across IDE, 2.0, and agy CLI locations.

    Returns a list of (label, path) — e.g. ('antigravity', ~/.gemini/antigravity),
    ('antigravity-ide', ~/.gemini/antigravity-ide), and
    ('antigravity-cli', ~/.gemini/antigravity-cli).
    """
    system = platform.system()
    home = Path.home()

    candidates = []
    direct_candidates = []
    if system == "Darwin":
        candidates = [home / ".gemini", home / ".config/gemini"]
        direct_candidates = [
            home / "Library/Application Support/Antigravity",
            home / "Library/Application Support/antigravity",
            home / "Library/Application Support/Antigravity IDE",
        ]
    elif system == "Linux":
        candidates = [
            home / ".gemini", home / ".config/gemini",
            home / ".local/share/gemini",
        ]
        direct_candidates = [
            home / ".config/Antigravity",
            home / ".config/Antigravity IDE",
            home / ".local/share/antigravity",
        ]
    elif system == "Windows":
        local_app = Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local'))
        roaming_app = Path(os.environ.get('APPDATA', home / 'AppData/Roaming'))
        candidates = [
            Path(os.environ.get('USERPROFILE', home)) / ".gemini",
            home / ".gemini",
            local_app / "gemini",
        ]
        direct_candidates = [
            roaming_app / "Antigravity",
            roaming_app / "Antigravity IDE",
            local_app / "Antigravity",
        ]
    else:
        candidates = [home / ".gemini"]

    found = []
    seen = set()

    def _add_store(label, sub):
        if not sub.is_dir():
            return
        try:
            key = str(sub.resolve()).lower()
        except OSError:
            key = str(sub).lower()
        if key in seen:
            return
        seen.add(key)
        found.append((label, sub))

    for base in candidates:
        if not base.is_dir():
            continue
        for pattern in ('antigravity*', 'agy*', 'jetski*'):
            for sub in sorted(base.glob(pattern)):
                if not sub.is_dir():
                    continue
                if pattern != 'antigravity*' and not any(
                    (sub / marker).exists() for marker in _DATASTORE_MARKERS
                ):
                    continue
                _add_store(sub.name, sub)

    for dsub in direct_candidates:
        if dsub.is_dir() and any(
            (dsub / marker).exists() for marker in _DATASTORE_MARKERS
        ):
            _add_store(dsub.name, dsub)

    return found


def default_ls_binary():
    """Locate the official language_server binary for this platform.

    Checks Antigravity, Antigravity IDE, Antigravity 2.0, and agy CLI install
    locations (or ANTIGRAVITY_LS_PATH override).
    """
    env_override = os.environ.get('ANTIGRAVITY_LS_PATH')
    if env_override and Path(env_override).exists():
        return Path(env_override)

    system = platform.system()
    home = Path.home()
    candidates = []
    glob_patterns = []

    if system == "Windows":
        local_app = Path(os.environ.get('LOCALAPPDATA', home / 'AppData/Local'))
        progs = local_app / 'Programs'
        candidates.extend([
            progs / 'antigravity' / 'resources' / 'bin' / 'language_server.exe',
            progs / 'Antigravity' / 'resources' / 'bin' / 'language_server.exe',
            progs / 'Antigravity IDE' / 'resources' / 'bin' / 'language_server.exe',
            local_app / 'antigravity' / 'bin' / 'language_server.exe',
            local_app / 'agy' / 'bin' / 'language_server.exe',
        ])
        for base in (
            progs / 'antigravity' / 'resources',
            progs / 'Antigravity' / 'resources',
            progs / 'Antigravity IDE' / 'resources',
            local_app / 'antigravity' / 'bin',
            local_app / 'agy' / 'bin',
            home / '.gemini',
        ):
            if base.is_dir():
                glob_patterns.append((base, '**/language_server*.exe'))
    elif system == "Darwin":
        candidates.extend([
            Path('/Applications/Antigravity.app/Contents/Resources/app/'
                 'extensions/antigravity/bin/language_server_macos_arm'),
            Path('/Applications/Antigravity.app/Contents/Resources/app/'
                 'extensions/antigravity/bin/language_server_macos_x64'),
            Path('/Applications/Antigravity IDE.app/Contents/Resources/app/'
                 'extensions/antigravity/bin/language_server_macos_arm'),
            home / 'Applications/Antigravity.app/Contents/Resources/app/'
                 'extensions/antigravity/bin/language_server_macos_arm',
            home / 'Applications/Antigravity IDE.app/Contents/Resources/app/'
                 'extensions/antigravity/bin/language_server_macos_arm',
        ])
    else:
        for base in (
            home / '.local' / 'share' / 'antigravity',
            home / '.gemini',
            Path('/opt/Antigravity'),
            Path('/usr/share/antigravity'),
        ):
            if base.is_dir():
                glob_patterns.append((base, '**/language_server*'))

    for c in candidates:
        if c.exists():
            return c
    for base, pat in glob_patterns:
        for match in sorted(base.glob(pat)):
            if match.is_file():
                return match
    return None


# ---------------------------------------------------------------------------
# LanguageServer discovery + API client (ported from antigravity-decryptor
# and antigravity-history; stdlib only)
# ---------------------------------------------------------------------------

LS_SERVICE = "exa.language_server_pb.LanguageServerService"
CONV_SERVICE = "product.v1.ConversationService"


def _csrf_headers(csrf_token=None):
    headers = {
        'Content-Type': 'application/json',
        'Connect-Protocol-Version': '1',
    }
    if csrf_token:
        headers['X-Codeium-Csrf-Token'] = csrf_token
        headers['x-antigravity-csrf-token'] = csrf_token
    return headers


def _daemon_dir(store_path):
    return Path(store_path) / 'daemon'


def read_discovery_records(store_path):
    """Read daemon/ls_*.json discovery files -> list of dicts (newest last)."""
    records = []
    ddir = _daemon_dir(store_path)
    if not ddir.is_dir():
        return records
    for f in sorted(ddir.glob('ls_*.json')):
        try:
            from extraction_helpers import read_text_lossless
            data = json.loads(read_text_lossless(f))
            data['_file'] = str(f)
            data['_mtime'] = f.stat().st_mtime
            records.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    records.sort(key=lambda r: r.get('_mtime', 0))
    return records


def _port_open(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _api_call(port, method, params=None, csrf_token=None, timeout=15,
              service=LS_SERVICE, host='127.0.0.1'):
    """POST a gRPC-web / Connect JSON call to the language server.

    Tries HTTPS with CSRF headers and plain HTTP (with CSRF headers when
    present, as required by Antigravity 2.0 / agy CLI). Returns parsed JSON or
    None.
    """
    # REST body: ensure_ascii=True produces pure-ASCII JSON, so UTF-8 encoding
    # is lossless regardless of transport charset handling — CJK content is
    # carried as \uXXXX escapes and restored identically by any JSON parser.
    body = json.dumps(params or {}, ensure_ascii=True).encode('utf-8')
    attempts = []
    headers = _csrf_headers(csrf_token)

    if csrf_token:
        attempts.append((
            f"https://{host}:{port}/{service}/{method}",
            headers,
            True,
        ))
    attempts.append((
        f"http://{host}:{port}/{service}/{method}",
        headers,
        False,
    ))

    for url, req_headers, use_ssl in attempts:
        try:
            req = urllib.request.Request(url, data=body, method='POST')
            for k, v in req_headers.items():
                req.add_header(k, v)
            ctx = ssl._create_unverified_context() if use_ssl else None
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                if resp.status >= 400:
                    continue
                raw = resp.read()
                try:
                    from extraction_helpers import decode_bytes_lossless
                    return json.loads(decode_bytes_lossless(raw))
                except json.JSONDecodeError:
                    return None
        except (urllib.error.URLError, OSError, ssl.SSLError,
                socket.timeout, ValueError):
            continue
    return None


def is_server_alive(port, csrf_token=None, timeout=5, host='127.0.0.1'):
    """Probe GetAllCascadeTrajectories; returns True if the server responds."""
    return _api_call(port, "GetAllCascadeTrajectories", timeout=timeout,
                     csrf_token=csrf_token, host=host) is not None


def get_cascade_trajectory(port, cascade_id, csrf_token=None, timeout=60,
                           host='127.0.0.1'):
    """GetCascadeTrajectory -> raw trajectory JSON or None."""
    return _api_call(port, "GetCascadeTrajectory",
                     {"cascadeId": cascade_id}, timeout=timeout,
                     csrf_token=csrf_token, host=host)


def list_product_conversations(port, csrf_token=None, timeout=10,
                               host='127.0.0.1'):
    """List conversations via product.v1.ConversationService (Antigravity 2.0 / agy CLI)."""
    items = []
    page_token = ''
    for _ in range(25):
        params = {'pageSize': 100, 'includeArchived': True}
        if page_token:
            params['pageToken'] = page_token
        res = _api_call(
            port, 'ListConversations', params=params,
            csrf_token=csrf_token, timeout=timeout,
            service=CONV_SERVICE, host=host,
        )
        if not isinstance(res, dict):
            break
        batch = res.get('conversations') or []
        items.extend(batch)
        page_token = res.get('nextPageToken') or ''
        if not page_token or not batch:
            break
    return items


def fetch_model_catalog(port, csrf_token=None, timeout=15, host='127.0.0.1'):
    """Fetch the LSP's model catalog via GetAvailableModels.

    The language server serves a catalog of every model it can route to
    (including the current login's available models). Each entry maps the
    obfuscated ``MODEL_PLACEHOLDER_M*`` id back to the REAL model name (the
    catalog key, e.g. ``gemini-3-flash`` / ``claude-opus-4-6-thinking``) plus
    provider, display name, token limits, and per-model quota.

    Returns ``{placeholder: {'model': real_name, 'api_provider': ...,
    'display_name': ..., 'max_tokens': ...}}`` for every entry whose catalog
    key is a real model name (entries whose key is itself obfuscated — e.g.
    ``chat_20706`` / ``MODEL_CHAT_*`` internal models — are skipped, since
    their placeholder gives no real name to resolve to).
    """
    raw = _api_call(port, "GetAvailableModels", params={},
                    csrf_token=csrf_token, timeout=timeout, host=host)
    models = ((raw or {}).get('response') or {}).get('models') or {}
    catalog = {}
    for key, v in models.items():
        if not isinstance(v, dict):
            continue
        ph = v.get('model')
        if not ph or not str(ph).startswith('MODEL_PLACEHOLDER_M'):
            continue
        # Skip entries whose catalog *key* is also obfuscated (internal only).
        if str(key).startswith(('MODEL_', 'chat_')):
            continue
        catalog[str(ph)] = {
            'model': str(key),
            'api_provider': v.get('apiProvider'),
            'display_name': v.get('displayName'),
            'max_tokens': v.get('maxTokens'),
        }
    return catalog


def launch_server(store_path, ls_binary=None, verbose=True):
    """Launch the official language server in standalone persistent mode.

    Ported from antigravity-decryptor internal/server/launcher.go, with the
    launch flags taken from the official app (dist/languageServer.js).

    Note: the standalone LS logs its random HTTPS/HTTP ports to stdout/stderr
    ("Language server listening on random port at N for HTTP") but does NOT
    write a daemon discovery file — that file is written by the Electron app
    when it launches the LS itself. So we capture the LS log and parse the
    ports out of it, then probe for liveness.

    Returns (port, csrf_token) or (None, None) on failure.
    """
    binary = ls_binary or default_ls_binary()
    if binary is None or not Path(binary).exists():
        if verbose:
            print(f"  ⚠️  language_server binary not found; set "
                  f"ANTIGRAVITY_LS_PATH to override")
        return None, None, None

    flags = [
        str(binary),
        "--standalone",
        "--override_ide_name", "antigravity",
        "--subclient_type", "hub",
        "--override_ide_version", "0.0.0",
        "--override_user_agent_name", "antigravity",
        "--api_server_url", "https://generativelanguage.googleapis.com",
        "--cloud_code_endpoint", "https://daily-cloudcode-pa.googleapis.com",
        "--enable_sidecars",
        # The official app passes getAppDataDirName() — the datastore *name*
        # (e.g. "antigravity"), which the LS resolves under ~/.gemini/ itself.
        "--app_data_dir", Path(store_path).name,
    ]

    # Capture the LS log in the system temp dir, never in the live source
    # datastore (the extractor must not write into the files it reads).
    log_path = None
    ls_log = None
    try:
        fd, log_path = tempfile.mkstemp(prefix='antigravity_ls_', suffix='.log')
        ls_log = os.fdopen(fd, 'wb')
    except OSError:
        log_path = None
        ls_log = None

    try:
        # stdin=DEVNULL mirrors the official app, which closes the child's
        # stdin immediately to stop the LS from blocking on interactive input.
        if platform.system() == "Windows":
            creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            proc = subprocess.Popen(
                flags, stdin=subprocess.DEVNULL,
                stdout=ls_log, stderr=ls_log,
                creationflags=creationflags,
            )
        else:
            proc = subprocess.Popen(
                flags, stdin=subprocess.DEVNULL,
                stdout=ls_log, stderr=ls_log,
                start_new_session=True,
            )
    except OSError as e:
        if verbose:
            print(f"  ⚠️  Could not launch language server: {e}")
        if ls_log:
            ls_log.close()
        if log_path:
            try:
                Path(log_path).unlink(missing_ok=True)
            except OSError:
                pass
        return None, None, None

    if verbose:
        print(f"  🚀 Launched language server (pid {proc.pid})…")

    port_re = re.compile(r'listening on random port at (\d+) for (HTTPS|HTTP)')
    deadline = time.time() + 30
    port = None
    csrf = None

    try:
        while time.time() < deadline:
            # 1. Parse the advertised ports from the LS log.
            if log_path is not None:
                try:
                    from extraction_helpers import iter_text_lossless
                    for line in iter_text_lossless(log_path):
                        for m in port_re.finditer(line):
                            p = int(m.group(1))
                            # Prefer the HTTP port (no TLS/CSRF, like the Go tool).
                            if m.group(2) == 'HTTP' and port is None:
                                port = p
                except OSError:
                    pass

            # 2. Also accept a discovery file written for our pid, if any.
            if port is None:
                for rec in read_discovery_records(store_path):
                    if rec.get('pid') == proc.pid:
                        p = rec.get('httpPort') or rec.get('httpsPort')
                        if p:
                            port, csrf = p, rec.get('csrfToken')
                            break

            # 3. Probe liveness on the found port.
            if port is not None:
                if is_server_alive(port, timeout=5):
                    if verbose:
                        print(f"  ✅ Language server ready on port {port}")
                    if log_path:
                        try:
                            Path(log_path).unlink(missing_ok=True)
                        except OSError:
                            pass  # child still holds the handle on Windows
                    return port, csrf, proc
                port = None  # not ready yet; keep waiting

            time.sleep(0.5)
    finally:
        if ls_log is not None:
            # Parent handle only — the child inherited its own copy, so
            # closing here is safe and prevents a handle leak per run.
            ls_log.close()

    if verbose:
        print("  ⚠️  language server did not become ready within 30s")
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    except OSError:
        pass
    # Tidy up the standalone log once the child has exited (its handle to the
    # file is released, so the unlink can succeed even on Windows).
    if log_path:
        try:
            Path(log_path).unlink(missing_ok=True)
        except OSError:
            pass
    return None, None, None


def _env_server_for_store(store_path):
    """Return (host, port, csrf) from ANTIGRAVITY_LS_ADDRESS if it matches store_path."""
    addr = os.environ.get('ANTIGRAVITY_LS_ADDRESS')
    if not addr or ':' not in addr:
        return None
    host, port_str = addr.rsplit(':', 1)
    try:
        port = int(port_str)
    except ValueError:
        return None
    host = host.strip() or '127.0.0.1'
    csrf = os.environ.get('ANTIGRAVITY_CSRF_TOKEN')
    env_dir = os.environ.get('ANTIGRAVITY_APP_DATA_DIR')
    if env_dir:
        sp = Path(store_path)
        ep = Path(env_dir)
        try:
            same_path = sp.resolve() == ep.resolve()
        except OSError:
            same_path = str(sp).lower() == str(ep).lower()
        if not same_path and sp.name.lower() != ep.name.lower():
            return None
    return host, port, csrf


def acquire_server_endpoint(store_path, ls_binary=None, verbose=True):
    """Locate or launch a language server for ``store_path``.

    Checks, in order:
      1. ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN env vars (agy CLI / 2.0)
      2. daemon/ls_*.json discovery records under ``store_path``
      3. Launching a standalone language server via ``launch_server``

    Returns ``(host, port, csrf_token, proc_or_None)``.
    """
    env_info = _env_server_for_store(store_path)
    if env_info is not None:
        host, port, tok = env_info
        if is_server_alive(port, tok, host=host):
            if verbose:
                print(f"  ♻️  Using live language server from env on {host}:{port}")
            return host, port, tok, None

    for rec in read_discovery_records(store_path):
        p = rec.get('httpPort') or rec.get('httpsPort')
        if p and _port_open('127.0.0.1', p):
            tok = rec.get('csrfToken')
            if is_server_alive(p, tok):
                if verbose:
                    print(f"  ♻️  Reusing live language server on port {p}")
                return '127.0.0.1', p, tok, None

    port, csrf, proc = launch_server(store_path, ls_binary=ls_binary,
                                     verbose=verbose)
    if port is not None:
        return '127.0.0.1', port, csrf, proc
    return '127.0.0.1', None, None, None


def acquire_server(store_path, ls_binary=None, verbose=True):
    """Reuse a live server (env or daemon discovery) or launch a new one.

    Returns (port, csrf_token, proc_or_None). When the server is launched
    here, proc is the child Popen so the caller can terminate it after use;
    when reusing an existing server, proc is None (do NOT kill it).
    """
    _, port, csrf, proc = acquire_server_endpoint(
        store_path, ls_binary=ls_binary, verbose=verbose
    )
    return port, csrf, proc


# ---------------------------------------------------------------------------
# Step parser (ported from antigravity-history parser.py + decryptor
# normalized.go)
# ---------------------------------------------------------------------------

class FieldLevel:
    DEFAULT = "default"
    THINKING = "thinking"
    FULL = "full"


_SYSTEM_SOURCE = "CORTEX_STEP_SOURCE_SYSTEM"
_SYSTEM_STEP_TYPES = {
    "CORTEX_STEP_TYPE_CONVERSATION_HISTORY",
    "CORTEX_STEP_TYPE_KNOWLEDGE_ARTIFACTS",
    "CORTEX_STEP_TYPE_EPHEMERAL_MESSAGE",
    "CORTEX_STEP_TYPE_CHECKPOINT",
}


_DIFF_PREFIX = {
    "UNIFIED_DIFF_LINE_TYPE_INSERT": "+",
    "UNIFIED_DIFF_LINE_TYPE_DELETE": "-",
    "UNIFIED_DIFF_LINE_TYPE_CONTEXT": " ",
}


def _normalize_diff(diff):
    """Normalize diff (str or structured dict) to a string."""
    if isinstance(diff, str):
        return diff
    if isinstance(diff, dict):
        lines_data = (diff.get("unifiedDiff") or {}).get("lines") or []
        if not lines_data:
            return str(diff)
        parts = []
        for line in lines_data:
            text = line.get("text", "")
            prefix = _DIFF_PREFIX.get(line.get("type", ""), " ")
            parts.append(f"{prefix}{text}")
        return "\n".join(parts)
    return str(diff)


def _extract_step_text(step):
    """Extract human-readable text from a step, mirroring decryptor's logic."""
    ui = step.get("userInput")
    if isinstance(ui, dict):
        for k in ("userResponse", "text", "content"):
            if ui.get(k):
                return ui[k]
    pr = step.get("plannerResponse")
    if isinstance(pr, dict):
        for k in ("modifiedResponse", "response", "text"):
            if pr.get(k):
                return pr[k]
        if pr.get("thinking"):
            return "*Thinking:*\n" + pr["thinking"]
    tb = step.get("taskBoundary")
    if isinstance(tb, dict):
        name = tb.get("taskName", "")
        summary = tb.get("taskSummary", "")
        if name or summary:
            return f"**Task**: {name}\n{summary}".strip()
    em = step.get("errorMessage") or step.get("error")
    if isinstance(em, dict):
        inner = em.get("error") if isinstance(em.get("error"), dict) else em
        for k in ("userErrorMessage", "shortError", "fullError", "message", "text"):
            if inner.get(k):
                return inner[k]
    isub = step.get("invokeSubagent") or step.get("subagent")
    if isinstance(isub, dict):
        for k in ("response", "output", "result", "summary", "prompt", "task", "description", "message"):
            if isub.get(k):
                val = isub[k]
                return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
    for key in ("notifyUser", "conversationHistory", "ephemeralMessage",
                "knowledgeArtifacts", "systemMessage", "checkpoint"):
        sub = step.get(key)
        if isinstance(sub, dict):
            for text_key in ("text", "message", "content", "summary", "systemPrompt",
                             "prompt", "knowledgeArtifactSummary", "userIntent"):
                if sub.get(text_key):
                    val = sub[text_key]
                    return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
    return step.get("text", "")


def _extract_step_payload(step):
    """Return non-metadata payload fields on a raw step dict for lossless fallback."""
    return {
        k: v for k, v in step.items()
        if k not in ("type", "stepType", "status", "metadata")
        and v not in (None, "", {}, [])
    }


def _parse_system_step(step, step_type, include_full):
    """Parse system/error/history/checkpoint steps without discarding prompt/state data."""
    md = step.get("metadata") or {}
    text = _extract_step_text(step)
    payload = _extract_step_payload(step)
    if not text and payload:
        text = json.dumps(payload, ensure_ascii=False)
    if not text and not payload:
        return None
    msg = {
        "role": "system",
        "step_type": step_type or None,
        "content": text or "",
    }
    if md.get("source"):
        msg["source"] = md["source"]
    if include_full and payload:
        msg["step_payload"] = payload
    return msg


def _parse_invoke_subagent(step, include_thinking, include_full):
    """Parse CORTEX_STEP_TYPE_INVOKE_SUBAGENT step retaining prompt, response, and child IDs."""
    sub = step.get("invokeSubagent") or step.get("subagent") or {}
    md = step.get("metadata") or {}
    tc = md.get("toolCall") if isinstance(md.get("toolCall"), dict) else {}
    args = _parse_arguments_json(tc.get("argumentsJson")) if tc else {}
    if not isinstance(args, dict):
        args = {}

    child_id = None
    for container in (sub, args):
        if isinstance(container, dict):
            for k in ("cascadeId", "conversationId", "subagentConversationId",
                      "childConversationId", "agentId", "ConversationId"):
                if container.get(k):
                    child_id = container[k]
                    break
        if child_id:
            break

    role_name = None
    for container in (sub, args):
        if isinstance(container, dict):
            for k in ("agentName", "subagentType", "role", "typeName", "Role", "TypeName"):
                if container.get(k):
                    role_name = container[k]
                    break
        if role_name:
            break

    prompt = None
    for container in (sub, args):
        if isinstance(container, dict):
            for k in ("prompt", "task", "instruction", "Prompt", "Task"):
                if container.get(k):
                    prompt = container[k]
                    break
        if prompt:
            break

    content = ""
    for k in ("response", "output", "result", "summary", "message", "text"):
        val = sub.get(k) if isinstance(sub, dict) else None
        if val:
            content = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            break
    if not content:
        content = prompt or (json.dumps(sub, ensure_ascii=False) if sub else "[Invoke Subagent]")

    msg = {
        "role": "tool",
        "tool_name": tc.get("name") or "invoke_subagent",
        "content": content,
    }
    if child_id:
        msg["subagent_conversation_id"] = child_id
    if role_name:
        msg["subagent_role"] = role_name
    if (include_thinking or include_full) and prompt:
        msg["subagent_prompt"] = prompt
    if include_full and sub:
        msg["subagent_payload"] = sub
    return msg


def _parse_user_input(step, include_full):
    ui = step.get("userInput") or {}
    content = ui.get("userResponse") or ui.get("text") or ""
    if not content:
        return None
    msg = {"role": "user", "content": content}
    if include_full:
        state = ui.get("activeUserState") or {}
        doc = state.get("activeDocument") or {}
        if doc.get("absoluteUri"):
            msg["active_file"] = doc["absoluteUri"]
            msg["editor_language"] = doc.get("editorLanguage", "")
        if ui.get("items"):
            msg["items"] = ui["items"]
    return msg


def _parse_planner_response(step, include_thinking, include_full):
    pr = step.get("plannerResponse") or {}
    content = pr.get("modifiedResponse") or pr.get("response") or ""
    thinking = pr.get("thinking") or ""
    if not content and not (include_thinking and thinking):
        return None
    msg = {"role": "assistant", "content": content}
    if include_thinking:
        if thinking:
            msg["thinking"] = thinking
        if pr.get("stopReason"):
            msg["stop_reason"] = pr["stopReason"]
    if include_full:
        # Model is attached centrally in _parse_step (real name recovered from
        # trajectory-level generatorMetadata when the step metadata only
        # carries Antigravity's MODEL_PLACEHOLDER_M* scrub value).
        if pr.get("thinkingDuration"):
            msg["thinking_duration"] = pr["thinkingDuration"]
        if pr.get("messageId"):
            msg["message_id"] = pr["messageId"]
        if pr.get("toolCalls"):
            msg["tool_calls"] = pr["toolCalls"]
    return msg


def _parse_code_action(step, include_full):
    ca = step.get("codeAction") or {}
    action_spec = ca.get("actionSpec") or {}
    command_spec = action_spec.get("command") or {}
    description = ca.get("description", "") or command_spec.get("instruction", "")
    file_path = ""
    action_result = ca.get("actionResult") or {}
    edit = action_result.get("edit") or {}
    if edit.get("absoluteUri"):
        file_path = edit["absoluteUri"]
    elif command_spec.get("targetFile"):
        file_path = command_spec["targetFile"]
    else:
        cf = action_spec.get("createFile") or {}
        p = cf.get("path")
        if isinstance(p, dict):
            file_path = p.get("absoluteUri") or ""
        elif isinstance(p, str):
            file_path = p

    summary = f"[Code Edit] {file_path}" if file_path else "[Code Edit]"
    if description:
        summary += f"\n{description}"

    msg = {"role": "tool", "tool_name": "code_edit", "content": summary}
    if file_path:
        msg["file_path"] = file_path

    if include_full:
        if edit.get("diff"):
            msg["diff"] = _normalize_diff(edit["diff"])
        if action_spec:
            msg["action_spec"] = action_spec
        artifact = ca.get("artifactMetadata") or {}
        if artifact.get("summary"):
            msg["artifact_summary"] = artifact["summary"]
        if artifact.get("artifactType"):
            msg["artifact_type"] = artifact["artifactType"]
        if ca.get("isArtifactFile"):
            msg["is_artifact"] = True
    return msg


def _parse_run_command(step, include_thinking, include_full):
    rc = step.get("runCommand") or {}
    command = (rc.get("commandLine") or rc.get("proposedCommandLine")
               or rc.get("command") or "")
    if not command:
        return None
    msg = {"role": "tool", "tool_name": "run_command", "content": command}
    if include_thinking:
        if rc.get("cwd"):
            msg["cwd"] = rc["cwd"]
        if rc.get("exitCode") is not None:
            msg["exit_code"] = rc["exitCode"]
        if rc.get("commandId"):
            msg["command_id"] = rc["commandId"]
    if include_full:
        output = (
            (rc.get("combinedOutput") or {}).get("full")
            or rc.get("output")
            or rc.get("stdout")
        )
        if output:
            msg["output"] = output
        if rc.get("stderr"):
            msg["stderr"] = rc["stderr"]
    return msg


def _parse_view_file(step, include_thinking):
    vf = step.get("viewFile") or {}
    path = (vf.get("absolutePathUri") or vf.get("filePath")
            or vf.get("path") or "")
    content = vf.get("content") or ""
    if not path and not content:
        return None
    msg = {"role": "tool", "tool_name": "view_file",
           "content": content or path}
    if path:
        msg["file_path"] = path
    if include_thinking:
        if vf.get("numLines"):
            msg["num_lines"] = vf["numLines"]
        if vf.get("numBytes"):
            msg["num_bytes"] = vf["numBytes"]
    return msg


def _parse_search_web(step, include_full):
    sw = step.get("searchWeb") or {}
    query = sw.get("query", "")
    summary = sw.get("summary", "")
    content = query
    if summary:
        content = f"{query}\n\n{summary}"
    msg = {"role": "tool", "tool_name": "search_web",
           "content": content or "[Web Search]"}
    if include_full:
        if summary:
            msg["search_summary"] = summary
        provider = (sw.get("thirdPartyConfig") or {}).get("provider")
        if provider:
            msg["search_provider"] = provider
        if sw.get("results") or sw.get("searchResults"):
            msg["results"] = sw.get("results") or sw.get("searchResults")
    return msg


def _parse_arguments_json(raw):
    """Parse ``metadata.toolCall.argumentsJson`` (JSON string) -> dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw
    return raw


_PLACEHOLDER_RE = re.compile(r"^\[[A-Z][A-Za-z ]{2,40}\]$")


def _tool_call_args_content(tool_call):
    """Rebuild a readable tool message from a model tool call's arguments.

    Used when a step's payload is cleared/absent (``CORTEX_STEP_STATUS_CLEARED``)
    or the payload parser has nothing to show: the call's arguments still
    record what the tool was asked to do, so surface them instead of a bare
    placeholder like ``[Web Search]``.
    """
    if not isinstance(tool_call, dict):
        return ""
    args = tool_call.get("args")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (json.JSONDecodeError, TypeError):
            return args or ""
    if not isinstance(args, dict):
        return ""
    name = tool_call.get("name") or ""
    # Preferred per-tool display fields (argument keys observed on raw data).
    keys_by_tool = {
        "list_dir": ("DirectoryPath", "directoryPath", "path"),
        "find_by_name": ("Pattern", "pattern"),
        "search_web": ("Query", "query"),
        "read_url_content": ("Url", "URL", "url"),
        "write_to_file": ("TargetFile", "targetFile", "File"),
        "replace_file_content": ("TargetFile", "targetFile", "File"),
        "multi_replace_file_content": ("TargetFile", "targetFile"),
        "code_edit": ("TargetFile", "targetFile", "File"),
        "run_command": ("CommandLine", "commandLine", "command"),
        "view_file": ("FilePath", "filePath", "path"),
    }
    for key in keys_by_tool.get(name, ()):
        val = args.get(key)
        if val:
            return str(val)
    if name == "command_status":
        cid = args.get("CommandId") or args.get("commandId")
        if cid is not None:
            return f"command {cid}"
    # Fallback: free-text description / instruction fields
    for key in ("Description", "description", "Instruction", "instruction",
                "Query", "query", "Prompt", "prompt"):
        val = args.get(key)
        if val:
            return str(val)
    return ""


def _parse_find(step, include_thinking):
    find = step.get("find") or {}
    out = find.get("rawOutput") or find.get("truncatedOutput") or ""
    pattern = find.get("pattern") or ""
    sdir = find.get("searchDirectory") or ""
    cmd = find.get("commandRun") or ""
    total = find.get("totalResults")
    content = out
    if not content:
        # The raw find payload carries the search spec (pattern / directory /
        # the exact fd command run) but not the output body; surface the spec
        # so the call's intent survives instead of a bare placeholder.
        bits = []
        if pattern:
            bits.append(f"pattern: {pattern}")
        if sdir:
            bits.append(f"in: {sdir}")
        if cmd:
            bits.append(cmd)
        content = "\n".join(bits)
    if total is not None:
        prefix = f"[{total} result(s)]"
        content = f"{prefix}\n{content}" if content else prefix
    msg = {"role": "tool", "tool_name": "find", "content": content}
    if include_thinking:
        if pattern:
            msg["pattern"] = pattern
        if sdir:
            msg["search_directory"] = sdir
        if total is not None:
            msg["total_results"] = total
        if cmd:
            msg["command"] = cmd
    return msg


def _parse_list_directory(step, include_thinking):
    ld = step.get("listDirectory") or {}
    path = (ld.get("directoryPathUri") or ld.get("directoryPath")
            or ld.get("path") or "")
    results = ld.get("results") or []
    lines = []
    for r in results:
        if not isinstance(r, dict):
            continue
        name = r.get("name") or ""
        if r.get("isDir"):
            lines.append(f"{name}/")
        else:
            size = r.get("sizeBytes")
            lines.append(f"{name} ({size} B)" if size else name)
    content = path
    if lines:
        content = f"{path}\n" + "\n".join(lines) if path else "\n".join(lines)
    msg = {"role": "tool", "tool_name": "list_dir",
           "content": content or "[List Directory]"}
    if path:
        msg["directory_path"] = path
    if include_thinking and lines:
        msg["entries"] = results
    return msg


def _parse_command_status(step, include_thinking):
    cs = step.get("commandStatus") or {}
    step_status = step.get("status") or ""
    err = step.get("error") or {}
    short_err = err.get("shortError") or ""
    cmd_id = cs.get("commandId")
    oc = cs.get("outputCharacterCount")
    wait = cs.get("waitDurationSeconds")
    bits = []
    if cmd_id is not None:
        bits.append(f"command {cmd_id}")
    if oc is not None:
        bits.append(f"{oc} output chars")
    if wait is not None:
        bits.append(f"waited {wait}s")
    content = "; ".join(bits)
    if short_err:
        content = (content + "; " if content else "") + f"ERROR: {short_err}"
    msg = {"role": "tool", "tool_name": "command_status", "content": content}
    if include_thinking:
        if cmd_id is not None:
            msg["command_id"] = cmd_id
        if step_status:
            # Preserve the raw step status under its own key.
            msg["step_status"] = step_status
        if oc is not None:
            msg["output_character_count"] = oc
        if wait is not None:
            msg["waited_duration_seconds"] = wait
        if err.get("fullError"):
            msg["error_detail"] = err["fullError"]
    return msg


def _parse_read_url_content(step):
    ru = step.get("readUrlContent") or {}
    url = ru.get("url") or ""
    body = (ru.get("content") or ru.get("markdown")
            or ru.get("body") or "")
    msg = {"role": "tool", "tool_name": "read_url",
           "content": body or url or "[Read URL]"}
    if url:
        msg["url"] = url
    return msg


def _parse_code_acknowledgement(step, include_full):
    ca = step.get("codeAcknowledgement") or {}
    infos = ca.get("codeAcknowledgementInfos") or []
    files = []
    diffs = []
    for info in infos:
        if not isinstance(info, dict):
            continue
        uri = info.get("uriPath") or ""
        if uri:
            files.append(uri)
        diff = _normalize_diff(info.get("diff"))
        if diff:
            diffs.append(diff)
    accepted = ca.get("isAccept")
    content = "Accepted code" if accepted else "Rejected code"
    if files:
        content += f" ({len(files)} file(s)): " + ", ".join(files)
    msg = {"role": "tool", "tool_name": "code_acknowledgement",
           "content": content}
    if include_full and diffs:
        msg["diffs"] = diffs
    return msg


def _parse_step(step, include_thinking, include_full, model_override=None):
    """Parse a single step -> message dict or None (skip system types).

    Model-originated tool steps carry ``metadata.toolCall``
    (``{id, name, argumentsJson}``); the real call id, tool name and parsed
    arguments are attached to the message so ``parse_steps`` can emit a linked
    assistant ``tool_calls`` entry + ``tool`` result pair.

    ``model_override`` (optional dict from :func:`_extract_step_models`) lets
    the caller attach the REAL model name recovered from the trajectory-level
    ``generatorMetadata`` instead of Antigravity's ``MODEL_PLACEHOLDER_M*``
    scrub value stored in per-step ``metadata.generatorModel``.
    """
    step_type = step.get("type") or step.get("stepType") or ""
    md = step.get("metadata") or {}

    # Preserve system/internal steps at FieldLevel.FULL so prompts, checkpoints,
    # system errors, and history packing are extracted; filter them only when
    # the caller explicitly requested a lower detail level (--basic).
    is_system_step = (
        md.get("source") == _SYSTEM_SOURCE
        or step_type in _SYSTEM_STEP_TYPES
        or step_type in (
            "CORTEX_STEP_TYPE_SYSTEM_MESSAGE",
            "CORTEX_STEP_TYPE_ERROR_MESSAGE",
        )
    )
    if not include_full and is_system_step:
        return None

    tc = md.get("toolCall")
    tool_call = None
    if isinstance(tc, dict) and tc.get("id"):
        tool_call = {
            "id": tc["id"],
            "name": tc.get("name") or "",
            "args": _parse_arguments_json(tc.get("argumentsJson")),
        }

    if step_type == "CORTEX_STEP_TYPE_USER_INPUT":
        msg = _parse_user_input(step, include_full)
    elif step_type == "CORTEX_STEP_TYPE_PLANNER_RESPONSE":
        msg = _parse_planner_response(step, include_thinking, include_full)
    elif step_type == "CORTEX_STEP_TYPE_CODE_ACTION":
        msg = _parse_code_action(step, include_full)
    elif step_type == "CORTEX_STEP_TYPE_CODE_ACKNOWLEDGEMENT":
        msg = _parse_code_acknowledgement(step, include_full)
    elif step_type == "CORTEX_STEP_TYPE_RUN_COMMAND":
        msg = _parse_run_command(step, include_thinking, include_full)
    elif step_type == "CORTEX_STEP_TYPE_VIEW_FILE":
        msg = _parse_view_file(step, include_thinking)
    elif step_type == "CORTEX_STEP_TYPE_FIND":
        msg = _parse_find(step, include_thinking)
    elif step_type == "CORTEX_STEP_TYPE_LIST_DIRECTORY":
        msg = _parse_list_directory(step, include_thinking)
    elif step_type == "CORTEX_STEP_TYPE_SEARCH_WEB":
        msg = _parse_search_web(step, include_full)
    elif step_type == "CORTEX_STEP_TYPE_READ_URL_CONTENT":
        msg = _parse_read_url_content(step)
    elif step_type == "CORTEX_STEP_TYPE_COMMAND_STATUS":
        msg = _parse_command_status(step, include_thinking)
    elif (step_type in ("CORTEX_STEP_TYPE_INVOKE_SUBAGENT", "CORTEX_STEP_TYPE_SUBAGENT_CALL")
          or "invokeSubagent" in step or "subagent" in step
          or (tool_call and tool_call.get("name") in ("invoke_subagent", "subagent"))):
        msg = _parse_invoke_subagent(step, include_thinking, include_full)
    elif is_system_step:
        msg = _parse_system_step(step, step_type, include_full)
    else:
        msg = None

    # A model tool call must never be silently dropped, even when its payload
    # parser returns None (e.g. an empty or cleared result).
    if msg is None and tool_call is not None:
        msg = {"role": "tool", "tool_name": tool_call["name"] or "tool",
               "content": ""}
    if msg is not None:
        if tool_call is not None:
            msg["_tool_call"] = tool_call
            msg["tool_call_id"] = tool_call["id"]
            if tool_call["name"]:
                msg["tool_name"] = tool_call["name"]

        # Model attribution (FULL level only, matching the documented level
        # contract). Prefer the real name recovered from the trajectory-level
        # generatorMetadata (model_override); fall back to the per-step
        # metadata value (which is often a MODEL_PLACEHOLDER_M* scrub). Users
        # never carry a model, so only annotate assistant/tool turns.
        if include_full and msg.get('role') != 'user' and model_override:
            real = model_override.get('model')
            if real:
                if not msg.get('model'):
                    msg['model'] = real
                # Prefer the *entry's* own placeholder over the step's scrub:
                # for forward-filled steps the step's scrub can belong to a
                # different entry than the model we attributed, which would
                # fabricate false (placeholder, provider) -> model pairs in the
                # empirical resolver map. The entry's placeholder is always
                # self-consistent with its real model.
                raw_model = model_override.get('placeholder')
                if not raw_model:
                    raw_model = md.get('generatorModel')
                if raw_model and str(raw_model).startswith('MODEL_PLACEHOLDER'):
                    msg['model_placeholder'] = raw_model
                if model_override.get('api_provider'):
                    msg['api_provider'] = model_override['api_provider']
            else:
                # No real name for this entry — keep the scrub value but still
                # carry the api_provider so the post-pass placeholder resolver
                # (catalog / provider-keyed empirical map) can disambiguate it.
                if md.get('generatorModel'):
                    msg.setdefault('model', md['generatorModel'])
                if model_override.get('api_provider'):
                    msg['api_provider'] = model_override['api_provider']
        elif include_full and msg.get('role') != 'user' and md.get('generatorModel'):
            msg.setdefault('model', md['generatorModel'])

        # CLEARED / absent step bodies (payload removed upstream): rebuild the
        # content from the call's arguments so the tool's intent survives
        # instead of a bare placeholder like "[Web Search]" / "[Code Edit]".
        content = str(msg.get("content") or "").strip()
        if (not content or _PLACEHOLDER_RE.match(content)) \
                and tool_call is not None:
            rebuilt = _tool_call_args_content(tool_call)
            if rebuilt:
                msg["content"] = rebuilt
        if step.get("status"):
            msg["step_status"] = step["status"]
            if step["status"] == "CORTEX_STEP_STATUS_CLEARED":
                msg["payload_cleared"] = True
                # A cleared step whose tool-call metadata did NOT survive the
                # upstream scrub has no arguments to rebuild from. Replace the
                # bare label with an explicit note so consumers know the body
                # was cleared rather than lost.
                cur = str(msg.get("content") or "").strip()
                if not cur or _PLACEHOLDER_RE.match(cur):
                    msg["content"] = "(payload cleared upstream)" if not cur \
                        else cur + " (payload cleared upstream)"
        return msg

    # Fallback: any other step with extractable text or structured payload
    text = _extract_step_text(step)
    payload = _extract_step_payload(step) if include_full else {}
    if not text and payload:
        text = json.dumps(payload, ensure_ascii=False)
    if text or payload or step.get("status") == "CORTEX_STEP_STATUS_CLEARED":
        role = (
            "system" if md.get("source") == _SYSTEM_SOURCE
            else ("assistant" if "RESPONSE" in step_type else "tool")
        )
        out = {
            "role": role,
            "tool_name": step_type,
            "content": text or "(payload cleared upstream)",
        }
        if step_type:
            out["step_type"] = step_type
        if md.get("source"):
            out["source"] = md["source"]
        if step.get("status"):
            out["step_status"] = step["status"]
        if include_full and payload:
            out["step_payload"] = payload
        return out
    return None


def parse_steps(steps, level=FieldLevel.FULL, step_models=None,
                fallback_model=None):
    """Parse raw API steps into structured messages.

    level: default (basic) / thinking (+thinking/timestamps/cwd/exit) /
           full (+diff/output/search/model). Defaults to full.

    Model-originated tool steps are emitted as an assistant ``tool_calls``
    entry followed by a ``tool``-role result message carrying the matching
    ``tool_call_id``. Consecutive tool steps sharing an ``executionId`` (one
    model turn issuing several parallel tool calls) are batched onto a single
    assistant message.

    ``step_models`` (optional, from :func:`_extract_step_models`) maps each
    step index to the real model recovered from the trajectory-level
    ``generatorMetadata``; the last known real model is forward-filled so a
    step that fell outside a mapped generatorMetadata block still gets the
    session's actual model rather than a bare placeholder.

    ``fallback_model`` (optional) is the session-level real model (the last
    generatorMetadata entry carrying one) applied to steps whose own entry
    mapped to no real name — older trajectories only record the real model on
    their final entry.
    """
    include_thinking = level in (FieldLevel.THINKING, FieldLevel.FULL)
    include_full = level == FieldLevel.FULL
    step_models = step_models or {}

    messages = []
    pending = []        # [(tool_call, tool_msg, timestamp, model_override)]
    pending_exec = None
    last_model = None   # forward-fill: last real model seen in this session

    def flush():
        nonlocal pending, pending_exec
        if not pending:
            return
        first_ts = pending[0][2]
        asst = {
            "role": "assistant",
            "content": "",
            # Raw source tool-call objects, preserved as-is.
            "tool_calls": [tc for tc, _, _, _ in pending],
        }
        if first_ts:
            asst["timestamp"] = first_ts
        # Attribute the batch with the real model of its (usually single) turn.
        for _, _, _, mo in pending:
            if not mo:
                continue
            if mo.get('model') and not asst.get('model'):
                asst['model'] = mo['model']
            if mo.get('placeholder') and not asst.get('model'):
                # No real name on this turn's entry: keep the scrub value so
                # the post-pass resolver (catalog / empirical map) can still
                # work; without it the model key would vanish entirely.
                asst['model'] = mo['placeholder']
            if mo.get('api_provider') and not asst.get('api_provider'):
                asst['api_provider'] = mo['api_provider']
            if mo.get('placeholder') and not asst.get('model_placeholder'):
                asst['model_placeholder'] = mo['placeholder']
            if asst.get('model') and asst.get('api_provider'):
                break
        messages.append(asst)
        for _, tmsg, _, _ in pending:
            messages.append(tmsg)
        pending = []
        pending_exec = None

    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        metadata = step.get("metadata") or {}
        exec_id = metadata.get("executionId")
        timestamp = metadata.get("createdAt") if include_thinking else None
        info = step_models.get(i)
        if info and info.get('model'):
            last_model = info
        # Resolve the real model for this step, in order:
        #   1. the step's own generatorMetadata entry (when it has a model),
        #   2. the step's own entry even when it has NO real name — the entry
        #      still carries the placeholder + api_provider, which the
        #      post-pass resolver (catalog / provider-keyed empirical map)
        #      needs to disambiguate later,
        #   3. the last real model seen so far in this session (forward-fill),
        #   4. the trajectory's final real model (older-format sessions),
        #   5. none -> caller falls back to the per-step placeholder value.
        if info and info.get('model'):
            model_override = info
        elif info:
            model_override = info
        elif last_model:
            model_override = last_model
        elif fallback_model and fallback_model.get('model'):
            model_override = fallback_model
        else:
            model_override = None
        msg = _parse_step(step, include_thinking, include_full, model_override)
        if msg is None:
            continue
        tool_call = msg.pop("_tool_call", None)
        if timestamp:
            msg["timestamp"] = timestamp
        if tool_call is not None:
            if pending and exec_id is not None and pending_exec == exec_id:
                pending.append((tool_call, msg, timestamp, model_override))
            else:
                flush()
                pending = [(tool_call, msg, timestamp, model_override)]
                pending_exec = exec_id
        else:
            flush()
            messages.append(msg)
    flush()
    return messages


def _extract_step_models(raw):
    """Map step index -> real model info from trajectory ``generatorMetadata``.

    Antigravity scrubs per-step ``metadata.generatorModel`` down to
    ``MODEL_PLACEHOLDER_M*`` values, but each ``generatorMetadata`` entry
    (one per model invocation, keyed by ``stepIndices``) still records the
    REAL model name:

      * ``chatModel.responseModel``  (current format, e.g. gemini-3.1-pro-low)
      * ``plannerConfig.modelName``  (older format, e.g. gemini-3-pro-high)

    plus ``chatModel.usage.apiProvider`` (e.g. API_PROVIDER_GOOGLE_GEMINI /
    API_PROVIDER_ANTHROPIC_VERTEX).

    Returns ``(step_map, fallback)`` where ``step_map`` is
    ``{step_index: {'model': str|None, 'api_provider': str|None,
    'placeholder': str|None}}`` and ``fallback`` is the LAST entry that
    carries a real model (older trajectories often only record the real name
    on their final generatorMetadata entry, with ``None`` on all earlier
    ones) — used as the session-level model for steps outside any mapped
    block or mapped to a model-less entry.
    """
    traj = raw.get('trajectory') if isinstance(raw, dict) else None
    if not isinstance(traj, dict):
        return {}, None
    out = {}
    fallback = None
    for gm in (traj.get('generatorMetadata') or []):
        if not isinstance(gm, dict):
            continue
        chat = gm.get('chatModel') or {}
        real = chat.get('responseModel')
        if not real or str(real).startswith('MODEL_PLACEHOLDER'):
            real = (gm.get('plannerConfig') or {}).get('modelName')
        if not real or str(real).startswith('MODEL_PLACEHOLDER'):
            real = None
        usage = chat.get('usage')
        provider = usage.get('apiProvider') if isinstance(usage, dict) else None
        entry = {'model': real, 'api_provider': provider,
                 'placeholder': chat.get('model')}
        if real:
            fallback = entry
        for si in (gm.get('stepIndices') or []):
            out[si] = entry
    return out, fallback


def _extract_steps(raw):
    """Pull the steps array out of a GetCascadeTrajectory response.

    Response shape (loose): {trajectory: {steps: [...]}, ...} or
    {steps: [...]} or {messages: [...]}.
    """
    if not isinstance(raw, dict):
        return []
    traj = raw.get("trajectory")
    if isinstance(traj, dict):
        steps = traj.get("steps")
        if isinstance(steps, list):
            return steps
    for key in ("steps", "messages"):
        val = raw.get(key)
        if isinstance(val, list):
            return val
    return []


# ---------------------------------------------------------------------------
# Antigravity extraction
# ---------------------------------------------------------------------------

def _decode_summary_bytes(raw_bytes):
    """Decode a serialized Summary protobuf payload -> dict."""
    s = {}
    for sf, sw, sv in _pb_fields(raw_bytes):
        if sf == 1 and sw == 2:
            s['title'] = _pb_str(sv)
        elif sf == 2 and sw == 0:
            s['message_count'] = sv
        elif sf == 3 and sw == 2:
            s['created_at'] = _pb_timestamp(_pb_fields(sv))
        elif sf == 4 and sw == 2:
            s['agent_uuid'] = _pb_str(sv)
        elif sf == 7 and sw == 2:
            s['updated_at'] = _pb_timestamp(_pb_fields(sv))
        elif sf == 9 and sw == 2:
            ws = {}
            for wf, ww, wv in _pb_fields(sv):
                if wf == 1 and ww == 2:
                    ws['uri'] = _pb_str(wv)
                elif wf == 2 and ww == 2:
                    ws['uri_alt'] = _pb_str(wv)
                elif wf == 4 and ww == 2:
                    ws['branch'] = _pb_str(wv)
                elif wf == 3 and ww == 2:
                    remotes = []
                    for rf, rw, rv in _pb_fields(wv):
                        if rw == 2:
                            remotes.append(_pb_str(rv))
                    ws['git_remotes'] = remotes
            s['workspace'] = ws
        elif sf == 10 and sw == 2:
            s['last_active_at'] = _pb_timestamp(_pb_fields(sv))
        elif sf == 16 and sw == 0:
            s['size_hint'] = sv
        elif sf == 17 and sw == 2:
            d = {}
            for df, dw, dv in _pb_fields(sv):
                if df == 3 and dw == 2:
                    d['agent_uuid'] = _pb_str(dv)
                elif df == 7 and dw == 2:
                    d['encoded_uri'] = _pb_str(dv)
                elif df == 18 and dw == 2:
                    d['project_id'] = _pb_str(dv)
            s['details'] = d
        elif sf == 22 and sw == 0:
            s['kind'] = sv
    return s


def _decode_conversation_summaries(summaries_file):
    """Decode agyhub_summaries_proto.pb / jetbox_summaries_proto.pb into dicts.

    Schema (field numbers observed on real data):
      repeated Entry { 1: string uuid, 2: Summary }
    """
    summaries = []
    try:
        data = summaries_file.read_bytes()
    except OSError:
        return summaries

    try:
        top_fields = list(_pb_fields(data))
    except Exception as e:
        print(f"  ⚠️  Could not decode summaries protobuf: {e}")
        return summaries

    for f, w, v in top_fields:
        if f != 1 or w != 2:
            continue
        try:
            entry = {}
            for ef, ew, ev in _pb_fields(v):
                if ef == 1 and ew == 2:
                    entry['uuid'] = _pb_str(ev)
                elif ef == 2 and ew == 2:
                    entry['summary'] = _decode_summary_bytes(ev)
            if entry.get('uuid') or entry.get('summary'):
                summaries.append(entry)
        except Exception:
            # Skip a single malformed entry instead of aborting the whole file
            continue

    return summaries


def _clean_db_time(val):
    if not val or not isinstance(val, str):
        return None
    if val.startswith('0001-01-01'):
        return None
    return val


def _load_summaries_sqlite(db_path, store_name, db_records=None,
                           include_all_apps=False):
    """Load summaries and FTS plaintext chunks from conversation_summaries.db."""
    summaries = {}
    fts_chunks = defaultdict(list)
    db_path = Path(db_path)
    if not db_path.is_file():
        return summaries, fts_chunks

    conn = None
    try:
        conn = sqlite3.connect(
            db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5.0
        )
        conn.row_factory = sqlite3.Row
        tables = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if 'conversation_summaries' not in tables:
            return summaries, fts_chunks

        cols = [
            r[1] for r in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()
        ]
        sel_cols = [c for c in cols if c != 'raw_summary']
        has_raw = 'raw_summary' in cols
        recorded_rows = []
        target_name = store_name.lower()
        for row in conn.execute(
            f"SELECT {', '.join(cols)} FROM conversation_summaries"
        ):
            rd = dict(row)
            app_dir = (rd.get('app_data_dir') or '').strip()
            app_lower = Path(app_dir).name.lower() if app_dir else ''
            matches_store = (
                include_all_apps
                or app_lower == target_name
                or (not app_lower and target_name == 'antigravity-cli')
            )
            raw_blob = rd.pop('raw_summary', None) if has_raw else None
            clean_row = {
                k: (_clean_db_time(v) if 'time' in k else v)
                for k, v in rd.items()
            }
            if matches_store:
                recorded_rows.append(clean_row)
                cid = rd.get('conversation_id')
                if not cid:
                    continue
                summary = {}
                if raw_blob:
                    try:
                        summary = _decode_summary_bytes(bytes(raw_blob))
                    except Exception:
                        summary = {}
                title = rd.get('title') or rd.get('preview') or summary.get('title')
                if title:
                    summary['title'] = title
                if rd.get('step_count'):
                    summary.setdefault('message_count', rd['step_count'])
                mod_t = _clean_db_time(rd.get('last_modified_time'))
                if mod_t:
                    summary.setdefault('updated_at', mod_t)
                ui_t = _clean_db_time(rd.get('last_user_input_time'))
                if ui_t:
                    summary.setdefault('last_active_at', ui_t)
                ws_raw = rd.get('workspace_uris')
                if ws_raw and 'workspace' not in summary:
                    try:
                        uris = json.loads(ws_raw)
                        if isinstance(uris, list) and uris:
                            summary['workspace'] = {'uri': uris[0], 'uris': uris}
                    except (json.JSONDecodeError, TypeError):
                        pass
                details = summary.setdefault('details', {})
                if rd.get('project_id') and not details.get('project_id'):
                    details['project_id'] = rd['project_id']
                summary['db_row'] = {
                    k: v for k, v in clean_row.items()
                    if v not in (None, '', [], {})
                }
                summaries[cid] = summary

        if 'conversations_fts' in tables:
            for fr in conn.execute(
                "SELECT conversation_id, chunk_index, title, workspace, project, "
                "user_body, agent_body FROM conversations_fts "
                "ORDER BY conversation_id, chunk_index"
            ):
                cid = fr['conversation_id']
                if cid:
                    fts_chunks[cid].append({
                        'chunk_index': fr['chunk_index'],
                        'title': fr['title'],
                        'workspace': fr['workspace'],
                        'project': fr['project'],
                        'user_body': fr['user_body'],
                        'agent_body': fr['agent_body'],
                    })

        if db_records is not None and recorded_rows:
            db_records.append({
                'db_path': str(db_path),
                'store': store_name,
                'tables': sorted(tables),
                'summary_columns': sel_cols,
                'summary_count': len(recorded_rows),
                'fts_conversation_count': len(fts_chunks),
                'summaries': recorded_rows,
            })
    except (sqlite3.Error, OSError):
        pass
    finally:
        if conn is not None:
            conn.close()

    return summaries, fts_chunks


def _load_brain_transcript(brain_conv_dir, level=FieldLevel.FULL):
    """Parse plaintext .system_generated/logs/transcript_full.jsonl (or transcript.jsonl)."""
    logs_dir = Path(brain_conv_dir) / '.system_generated' / 'logs'
    if not logs_dir.is_dir():
        return None
    from extraction_helpers import iter_text_lossless

    messages = []

    def _consume(lines):
        """Parse one JSONL stream; return True if it yielded any line."""
        parsed = []
        saw_line = False
        for raw_line in lines:
            saw_line = True
            s = raw_line.strip()
            if not s:
                continue
            try:
                entry = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue

            src = entry.get('source', '')
            stype = entry.get('type', '')
            full_step_type = f'CORTEX_STEP_TYPE_{stype}' if stype and not stype.startswith('CORTEX_') else stype

            if src == 'SYSTEM' or stype in ('CHECKPOINT', 'CONVERSATION_HISTORY', 'KNOWLEDGE_ARTIFACTS', 'EPHEMERAL_MESSAGE'):
                if level != FieldLevel.FULL and (
                    full_step_type in _SYSTEM_STEP_TYPES or src == 'SYSTEM'
                ):
                    continue
                role = 'system'
            elif src == 'USER_EXPLICIT' or stype == 'USER_INPUT':
                role = 'user'
            else:
                role = 'assistant'

            content = entry.get('content')
            if not isinstance(content, str):
                content = '' if content is None else str(content)
            thinking = entry.get('thinking') if level != FieldLevel.DEFAULT else None
            tool_calls = entry.get('tool_calls') if level != FieldLevel.DEFAULT else None

            if not content.strip() and not thinking and not tool_calls:
                continue

            msg = {
                'role': role,
                'content': content,
                'step_type': stype or None,
                'source': src or None,
            }
            if entry.get('step_index') is not None:
                msg['step_index'] = entry['step_index']
            if entry.get('created_at'):
                msg['created_at'] = entry['created_at']
            if entry.get('status'):
                msg['status'] = entry['status']
            if thinking:
                msg['thinking'] = thinking
            if tool_calls:
                msg['tool_calls'] = tool_calls
            for opt_key in (
                'model', 'input_tokens', 'output_tokens', 'cache_read_tokens',
                'exit_code', 'error', 'tool_name', 'tool_results',
                'subagent_conversation_id', 'subagent_role', 'subagent_prompt',
                'step_payload',
            ):
                if level != FieldLevel.DEFAULT and entry.get(opt_key) is not None:
                    msg[opt_key] = entry[opt_key]
            parsed.append(msg)
        messages.extend(parsed)
        return saw_line

    had_lines = False
    for cand in (logs_dir / 'transcript_full.jsonl', logs_dir / 'transcript.jsonl'):
        if cand.is_file():
            try:
                had_lines = _consume(iter_text_lossless(cand))
                if had_lines:
                    break
            except OSError:
                continue

    if not had_lines:
        for chunk_dir_name in ('transcript_full', 'transcript'):
            cdir = logs_dir / 'chunks' / chunk_dir_name
            if cdir.is_dir():
                had_chunk_lines = False
                for cf in sorted(cdir.glob('*.jsonl')):
                    try:
                        if _consume(iter_text_lossless(cf)):
                            had_chunk_lines = True
                    except OSError:
                        continue
                if had_chunk_lines:
                    break

    return messages or None


def _fts_chunks_to_messages(chunks):
    """Convert conversations_fts rows into user/assistant messages."""
    messages = []
    for ch in chunks or []:
        ub = (ch.get('user_body') or '').strip()
        ab = (ch.get('agent_body') or '').strip()
        if ub:
            messages.append({
                'role': 'user',
                'content': ub,
                'chunk_index': ch.get('chunk_index'),
            })
        if ab:
            messages.append({
                'role': 'assistant',
                'content': ab,
                'chunk_index': ch.get('chunk_index'),
            })
    return messages


def _load_history_jsonl(history_file):
    """Read CLI history.jsonl into list + conversationId -> entries map."""
    entries = []
    by_conv = defaultdict(list)
    hp = Path(history_file)
    if not hp.is_file():
        return entries, by_conv
    try:
        from extraction_helpers import iter_text_lossless
        for line in iter_text_lossless(hp):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                entries.append(obj)
                cid = obj.get('conversationId')
                if cid:
                    by_conv[cid].append(obj)
    except OSError:
        pass
    return entries, by_conv


def _parse_annotation_pbtxt(ann_file):
    """Parse a tiny text proto like: last_user_view_time:{seconds:... nanos:...}"""
    try:
        text = ann_file.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    m = re.search(r'seconds:\s*(\d+)', text)
    if not m:
        return None
    seconds = int(m.group(1))
    n = re.search(r'nanos:\s*(\d+)', text)
    nanos = int(n.group(1)) if n else 0
    try:
        dt = datetime.fromtimestamp(seconds + nanos / 1e9, tz=timezone.utc)
        return dt.isoformat().replace('+00:00', 'Z')
    except (OverflowError, OSError, ValueError):
        return None


def _collect_brain_artifacts(brain_dir):
    """Collect plaintext brain artifacts (task/plan/walkthrough markdown)."""
    artifacts = []
    if not brain_dir.is_dir():
        return artifacts
    for md in sorted(brain_dir.glob('*.md')):
        meta = {}
        meta_file = md.with_name(md.name + '.metadata.json')
        if meta_file.exists():
            try:
                from extraction_helpers import read_text_lossless
                meta = json.loads(read_text_lossless(meta_file))
            except (json.JSONDecodeError, OSError):
                meta = {}
        try:
            from extraction_helpers import read_text_lossless
            content = read_text_lossless(md)
        except OSError:
            content = ''
        artifacts.append({
            'name': md.stem,
            'artifact_type': meta.get('artifactType'),
            'summary': meta.get('summary'),
            'updated_at': meta.get('updatedAt'),
            'content': content,
        })
    return artifacts


def _load_projects_config(projects_dir):
    """Load config/projects/<uuid>.json -> {project_id: {name, folder_uri, ...}}"""
    projects = {}
    if not projects_dir.is_dir():
        return projects
    for jf in projects_dir.glob('*.json'):
        try:
            from extraction_helpers import read_text_lossless
            p = json.loads(read_text_lossless(jf))
            pid = p.get('id')
            if not pid:
                continue
            folder = None
            for res in (p.get('projectResources') or {}).get('resources') or []:
                gf = (res or {}).get('gitFolder') or {}
                folder = gf.get('folderUri') or folder
            projects[pid] = {
                'name': p.get('name'),
                'folder_uri': folder,
                'updated_at': p.get('updatedAt'),
            }
        except (json.JSONDecodeError, OSError):
            continue
    return projects


def _pb_uuid_set(conv_dir):
    """UUIDs of physical .pb conversation bodies on disk."""
    uuids = set()
    if conv_dir.is_dir():
        for pb in conv_dir.glob('*.pb'):
            uuids.add(pb.stem)
    return uuids


def _fetch_messages(port, cascade_id, csrf_token, level=FieldLevel.FULL,
                    host='127.0.0.1'):
    """Fetch + parse one conversation via the LanguageServer API."""
    raw = get_cascade_trajectory(
        port, cascade_id, csrf_token, timeout=20, host=host
    )
    if not raw:
        return None
    steps = _extract_steps(raw)
    if not steps:
        return None
    step_models, fallback = _extract_step_models(raw)
    return parse_steps(steps, level, step_models, fallback)


def resolve_placeholder_models(api_messages, catalog):
    """Resolve remaining MODEL_PLACEHOLDER_M* models across all sessions.

    After per-step recovery (generatorMetadata) there are still placeholder
    models on sessions whose trajectory records the real name nowhere (e.g.
    ``796137b4`` — every generatorMetadata entry carries ``responseModel:
    None`` and no ``plannerConfig.modelName``). Antigravity's placeholder
    numbers are NOT globally stable (the same M-number can map to different
    models across configs/eras), so the mapping is derived two ways and
    merged, with the empirical map taking precedence:

      1. LSP catalog (``fetch_model_catalog``): the live model list, which
         pairs each ``MODEL_PLACEHOLDER_M*`` with the real catalog key.
      2. Empirical, provider-keyed: every message that DID get a real model
         also kept its ``model_placeholder`` + ``api_provider``; the majority
         (placeholder, provider) -> real-model pairing observed in THIS run is
         applied to matching placeholder-only messages. This covers retired
         models absent from the live catalog (e.g. M12 -> claude-opus-4-5-
         thinking) and is scoped by provider to avoid cross-provider aliasing
         (M12 is claude on ANTHROPIC_VERTEX but gemini-3-pro-high on
         GOOGLE_GEMINI).

    Mutates the message dicts in place (sets ``model`` to the resolved name
    and ``model_resolved_from_placeholder`` true). Returns the number of
    messages resolved.
    """
    # --- Build the empirical (placeholder, provider) -> model map ---
    # Majority vote per (placeholder, provider): the real model most often
    # observed alongside that scrub value + provider in this run.
    pair_votes = defaultdict(Counter)
    for msgs in api_messages.values():
        for m in msgs:
            if not isinstance(m, dict):
                continue
            ph = m.get('model_placeholder')
            mv = m.get('model')
            if (ph and mv and isinstance(mv, str)
                    and not mv.startswith('MODEL_PLACEHOLDER')):
                pair_votes[(ph, m.get('api_provider'))][mv] += 1
    # Confidence gate: only trust a pairing when the majority is decisive AND
    # well-observed (>=5 votes, >=80% share). Low-confidence pairings are left
    # out so the LSP catalog (authoritative for current ids) decides instead —
    # this keeps a 3-vote historical anomaly (e.g. M35 -> claude-opus-4-6-
    # thinking) from overriding the catalog's answer (M35 -> claude-sonnet-4-6).
    pair_map = {}
    for key, c in pair_votes.items():
        total = sum(c.values())
        top_model, top_count = c.most_common(1)[0]
        if total >= 5 and top_count / total >= 0.8:
            pair_map[key] = top_model

    # --- Apply ---
    resolved = 0
    for msgs in api_messages.values():
        for m in msgs:
            if not isinstance(m, dict):
                continue
            mv = m.get('model')
            if not isinstance(mv, str) or not mv.startswith('MODEL_PLACEHOLDER'):
                continue
            prov = m.get('api_provider')
            real = pair_map.get((mv, prov)) or pair_map.get((mv, None))
            if not real:
                real = (catalog or {}).get(mv, {}).get('model')
            if real and not real.startswith('MODEL_PLACEHOLDER'):
                m['model'] = real
                m.setdefault('model_placeholder', mv)
                m['model_resolved_from_placeholder'] = True
                resolved += 1
    return resolved


def extract_antigravity_store(store_path, port=None, csrf_token=None,
                              use_api=True, level=FieldLevel.FULL,
                              verbose=False, host='127.0.0.1',
                              db_records=None, history_records=None,
                              on_conversation=None):
    """Extract one Antigravity datastore (IDE, 2.0, backup, or agy CLI).

    Sources used in priority order per conversation:
      1. Live LanguageServer / ConversationService API (decrypted full steps)
      2. Plaintext brain logs (transcript_full.jsonl / transcript.jsonl)
      3. SQLite conversation_summaries.db + FTS plaintext bodies
      4. Protobuf summary indexes (agyhub_summaries_proto.pb, jetbox_summaries_proto.pb)
         and brain artifacts / annotations / implicit traces.

    Returns (conversations, implicit_conversations, stats). When
    on_conversation is given, each record is handed to it as soon as it is
    built (streaming) and the two returned lists are empty.
    """
    ag = Path(store_path)
    if not ag.is_dir():
        return [], [], {}

    surface = classify_antigravity_surface(ag)
    stats = {
        'summaries': 0,
        'bodies': 0,
        'implicit': 0,
        'brain_artifacts': 0,
        'via_api': 0,
        'via_transcript': 0,
        'via_fts': 0,
        'placeholder_resolved': 0,
        'surface': surface,
    }

    # Shared Antigravity 2.0/CLI projects (~/.gemini/config/projects) + per-store projects
    projects = _load_projects_config(ag.parent / 'config' / 'projects')
    projects.update(_load_projects_config(ag / 'config' / 'projects'))

    # Read protobuf summary indexes across both Antigravity IDE/2.0 and CLI names
    summaries = []
    for pb_name in ('agyhub_summaries_proto.pb', 'jetbox_summaries_proto.pb'):
        pb_file = ag / pb_name
        if pb_file.is_file():
            summaries.extend(_decode_conversation_summaries(pb_file))

    # Load SQLite conversation_summaries.db (in store or sibling antigravity-cli for antigravity)
    sqlite_summaries = {}
    fts_chunks = defaultdict(list)
    local_db = ag / 'conversation_summaries.db'
    shared_cli_db = ag.parent / 'antigravity-cli' / 'conversation_summaries.db'
    if local_db.is_file():
        sqlite_summaries, fts_chunks = _load_summaries_sqlite(
            local_db, ag.name, db_records=db_records
        )
    elif ag.name.lower() == 'antigravity' and shared_cli_db.is_file():
        sqlite_summaries, fts_chunks = _load_summaries_sqlite(
            shared_cli_db, ag.name, db_records=db_records
        )

    history_entries, history_by_conv = _load_history_jsonl(ag / 'history.jsonl')
    if history_records is not None and history_entries:
        history_records.append({
            'store': ag.name,
            'surface': surface,
            'history_file': str(ag / 'history.jsonl'),
            'entry_count': len(history_entries),
            'entries': history_entries,
        })

    conv_dir = ag / 'conversations'
    implicit_dir = ag / 'implicit'
    brain_dir = ag / 'brain'
    ann_dir = ag / 'annotations'

    conversations = []
    seen_uuids = set()

    # --- Build the candidate list (uuid -> base metadata) ---
    candidates = {}

    for s in summaries:
        uuid = s.get('uuid')
        summary = s.get('summary') or {}
        if not uuid:
            continue
        seen_uuids.add(uuid)
        candidates[uuid] = summary

    # Merge SQLite summary rows (fills missing titles/workspaces and adds DB-only sessions)
    for uuid, db_sum in sqlite_summaries.items():
        if uuid not in candidates:
            candidates[uuid] = db_sum
            seen_uuids.add(uuid)
        else:
            existing = candidates[uuid]
            for k, v in db_sum.items():
                if v and not existing.get(k):
                    existing[k] = v
            if db_sum.get('db_row'):
                existing['db_row'] = db_sum['db_row']

    # .pb files not present in the summary index (e.g. unindexed/recovered)
    for uuid in _pb_uuid_set(conv_dir) - seen_uuids:
        candidates[uuid] = {}
        seen_uuids.add(uuid)

    # Conversations present in brain/ (transcript logs or artifacts) but missing elsewhere
    if brain_dir.is_dir():
        for sub in brain_dir.iterdir():
            if not sub.is_dir() or sub.name in seen_uuids:
                continue
            artifacts = _collect_brain_artifacts(sub)
            has_logs = (
                (sub / '.system_generated' / 'logs' / 'transcript_full.jsonl').is_file()
                or (sub / '.system_generated' / 'logs' / 'transcript.jsonl').is_file()
            )
            if not artifacts and not has_logs:
                continue
            candidates[sub.name] = {'_brain_only': artifacts}
            seen_uuids.add(sub.name)

    # Merge live ConversationService metadata if LS serves Antigravity 2.0 / agy CLI
    if use_api and port is not None:
        for pc in list_product_conversations(port, csrf_token, timeout=10, host=host):
            cid = pc.get('id')
            if not cid:
                continue
            md = pc.get('metadata') or {}
            ann = pc.get('annotations') or {}
            st = pc.get('state') or {}
            csum = candidates.setdefault(cid, {})
            seen_uuids.add(cid)
            if not csum.get('title'):
                csum['title'] = ann.get('title') or st.get('summary')
            if not csum.get('created_at') and md.get('createTime'):
                csum['created_at'] = md['createTime']
            if not csum.get('updated_at') and st.get('updateTime'):
                csum['updated_at'] = st['updateTime']
            details = csum.setdefault('details', {})
            if md.get('projectId') and not details.get('project_id'):
                details['project_id'] = md['projectId']
            csum['product_conversation'] = pc

    stats['summaries'] = len(candidates)

    # --- Optional: fetch full messages via the language server API ---
    api_messages = {}
    if use_api and port is not None:
        cids = sorted(candidates.keys())
        if verbose:
            print(f"   📡 Fetching {len(cids)} conversations via LanguageServer…")
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                pool.submit(_fetch_messages, port, cid, csrf_token, level, host): cid
                for cid in cids
            }
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    msgs = fut.result()
                    if msgs:
                        api_messages[cid] = msgs
                except Exception:
                    continue
        stats['via_api'] = len(api_messages)

        # Resolve any remaining MODEL_PLACEHOLDER_M* models via the LSP model
        # catalog + a provider-keyed empirical map derived from this run.
        if api_messages:
            try:
                catalog = fetch_model_catalog(port, csrf_token, host=host)
                if verbose and catalog:
                    print(f"   📇 Model catalog from LSP: "
                          f"{len(catalog)} placeholder→model mappings")
            except Exception:
                catalog = {}
            stats['placeholder_resolved'] = \
                resolve_placeholder_models(api_messages, catalog)

    # --- Build conversation records ---
    for uuid, summary in candidates.items():
        brain_only = summary.pop('_brain_only', None)
        if brain_only is not None:
            summary = {}

        body_file = None
        body_size = None
        if conv_dir.is_dir():
            bf = conv_dir / f'{uuid}.pb'
            if bf.exists():
                body_file = str(bf)
                body_size = bf.stat().st_size
                stats['bodies'] += 1

        details = summary.get('details') or {}
        workspace = summary.get('workspace') or {}
        project_id = details.get('project_id')

        messages = api_messages.get(uuid, [])
        via_api = bool(messages)
        via_transcript = False
        via_fts = False

        if not messages and brain_dir.is_dir():
            tr_msgs = _load_brain_transcript(brain_dir / uuid, level=level)
            if tr_msgs:
                messages = tr_msgs
                via_transcript = True
                stats['via_transcript'] += 1

        if not messages and uuid in fts_chunks:
            fts_msgs = _fts_chunks_to_messages(fts_chunks[uuid])
            if fts_msgs:
                messages = fts_msgs
                via_fts = True
                stats['via_fts'] += 1

        # Session-level dominant real model (recovered from generatorMetadata),
        # recorded on the meta file so consumers have a single model answer.
        session_model = None
        if messages:
            real = [m['model'] for m in messages
                    if isinstance(m.get('model'), str)
                    and not m['model'].startswith('MODEL_PLACEHOLDER')]
            if real:
                session_model = Counter(real).most_common(1)[0][0]

        if via_api:
            src_fmt = 'antigravity-ls-api'
            note = 'Full conversation fetched via the official language server API (decrypted).'
        elif via_transcript:
            src_fmt = 'antigravity-transcript-jsonl'
            note = 'Conversation messages extracted from plaintext brain transcript logs.'
        elif via_fts:
            src_fmt = 'antigravity-sqlite-fts'
            note = 'Conversation text extracted from conversation_summaries.db FTS index.'
        elif summary.get('db_row') and not body_file:
            src_fmt = 'antigravity-sqlite-summary'
            note = 'Metadata extracted from conversation_summaries.db; no message body on disk.'
        else:
            src_fmt = 'antigravity-protobuf'
            note = ('Conversation body could not be fetched '
                    '(no live language server / API failure); '
                    'encrypted body recorded with size.')

        has_plaintext = via_api or via_transcript or via_fts

        conv = {
            'source': 'antigravity',
            'surface': surface,
            'source_format': src_fmt,
            'session_id': uuid,
            'title': summary.get('title'),
            'model': session_model,
            'message_count': summary.get('message_count') or len(messages) or None,
            'created_at': summary.get('created_at'),
            'updated_at': summary.get('updated_at'),
            'last_active_at': summary.get('last_active_at'),
            'workspace_uri': workspace.get('uri'),
            'git_branch': workspace.get('branch'),
            'git_remotes': workspace.get('git_remotes') or [],
            'agent_uuid': summary.get('agent_uuid') or details.get('agent_uuid'),
            'project_id': project_id,
            'body_encrypted': (not has_plaintext) and bool(body_file),
            'body_file': body_file,
            'body_size_bytes': body_size,
            'messages': messages,
            'note': note,
        }

        if summary.get('db_row'):
            conv['db_metadata'] = summary['db_row']
        if summary.get('product_conversation'):
            conv['product_conversation'] = summary['product_conversation']
        if uuid in history_by_conv:
            conv['cli_history'] = history_by_conv[uuid]

        subagent_calls = []
        seen_sub_ids = set()
        for m in messages:
            if not isinstance(m, dict):
                continue
            scid = m.get('subagent_conversation_id')
            if scid and scid not in seen_sub_ids:
                seen_sub_ids.add(scid)
                subagent_calls.append({
                    'conversation_id': scid,
                    'role': m.get('subagent_role'),
                })
            for tc in (m.get('tool_calls') or []):
                if not isinstance(tc, dict):
                    continue
                args = tc.get('args') if isinstance(tc.get('args'), dict) else {}
                for k in ('ConversationId', 'conversationId', 'cascadeId',
                          'subagentConversationId', 'childConversationId'):
                    cid_val = args.get(k)
                    if cid_val and cid_val not in seen_sub_ids:
                        seen_sub_ids.add(cid_val)
                        subagent_calls.append({
                            'conversation_id': cid_val,
                            'role': args.get('Role') or args.get('TypeName'),
                            'tool_name': tc.get('name'),
                        })
        if subagent_calls:
            conv['subagent_calls'] = subagent_calls

        if project_id and project_id in projects:
            conv['project'] = projects[project_id]

        # Plaintext annotations (text proto)
        if ann_dir.is_dir():
            ann = _parse_annotation_pbtxt(ann_dir / f'{uuid}.pbtxt')
            if ann:
                conv['last_user_view_time'] = ann

        # Plaintext brain artifacts (markdown plans + metadata)
        artifacts = brain_only or []
        if not artifacts and brain_dir.is_dir():
            artifacts = _collect_brain_artifacts(brain_dir / uuid)
        if artifacts:
            conv['brain_artifacts'] = artifacts
            stats['brain_artifacts'] += len(artifacts)

        if on_conversation is not None:
            on_conversation(conv)
        else:
            conversations.append(conv)

    # --- Implicit (background/unsaved) conversations — encrypted bodies ---
    implicit = []
    implicit_count = 0
    if implicit_dir.is_dir():
        for pb in sorted(implicit_dir.glob('*.pb')):
            st = pb.stat()
            rec = {
                'source': 'antigravity-implicit',
                'surface': surface,
                'source_format': 'antigravity-protobuf',
                'session_id': pb.stem,
                'title': None,
                'messages': [],
                'body_encrypted': True,
                'body_file': str(pb),
                'body_size_bytes': st.st_size,
                'body_mtime': datetime.fromtimestamp(
                    st.st_mtime, tz=timezone.utc
                ).isoformat().replace('+00:00', 'Z'),
                'note': 'Implicit/background conversation; body encrypted.',
            }
            implicit_count += 1
            if on_conversation is not None:
                on_conversation(rec)
            else:
                implicit.append(rec)
        stats['implicit'] = implicit_count

    return conversations, implicit, stats


def main():
    print("="*80)
    print("ANTIGRAVITY (GEMINI 3) DATA EXTRACTION")
    print("="*80)
    print()

    # Argument parsing (stdlib only, mirrors other extract_*.py scripts)
    arg_no_ls = False
    arg_ls_binary = None
    arg_level = FieldLevel.FULL
    arg_export_dir = None
    i = 1
    while i < len(sys.argv):
        a = sys.argv[i]
        if a in ('--help', '-h'):
            print("Usage: extract_antigravity.py [--no-ls] [--ls-binary PATH] [--basic] [--export_dir DIR]")
            print("  --no-ls          skip language-server API (protobuf summary only)")
            print("  --ls-binary PATH language_server binary (or ANTIGRAVITY_LS_PATH)")
            print("  --basic          only user/assistant/tool content (no thinking/diffs)")
            print("  --export_dir DIR export folder path (default: <cwd>/export/antigravity/)")
            return
        elif a == '--no-ls':
            arg_no_ls = True
        elif a == '--ls-binary':
            i += 1
            if i < len(sys.argv):
                arg_ls_binary = sys.argv[i]
        elif a.startswith('--ls-binary='):
            arg_ls_binary = a.split('=', 1)[1]
        elif a == '--basic':
            arg_level = FieldLevel.DEFAULT
        elif a in ('--export_dir', '--export-dir'):
            i += 1
            if i < len(sys.argv):
                arg_export_dir = sys.argv[i]
        elif a.startswith('--export_dir=') or a.startswith('--export-dir='):
            arg_export_dir = a.split('=', 1)[1]
        else:
            print(f"  Warning: unknown flag, ignoring: {a}")
        i += 1

    print("🔍 Searching for Antigravity datastores...")
    datastores = find_antigravity_datastores()

    if not datastores:
        print("❌ No Antigravity datastores found!")
        return

    print(f"✅ Found {len(datastores)} datastore(s):")
    for label, path in datastores:
        surface = classify_antigravity_surface(path)
        print(f"   - {label} [{surface}]: {path}")
    print()

    # Save: per-chat JSON + metadata.json under <export_dir>/<readable_time>/chats/
    from extraction_helpers import (
        make_chats_run_dir,
        resolve_export_dir,
        write_chat_record,
        write_json_file,
    )
    export_dir = resolve_export_dir('antigravity', arg_export_dir)

    db_records = []
    history_records = []
    per_store = {}
    launched_procs = []
    warned_missing_ls = False
    run_dir = None
    chats_dir = None
    used_ids = set()
    records_total = 0
    convs_total = 0
    implicit_total = 0
    total_bytes = 0
    current_label = None
    current_path = None

    def _stream_conv(conv):
        """Write one chat as soon as it is extracted (no record accumulation)."""
        nonlocal run_dir, chats_dir, records_total, convs_total
        nonlocal implicit_total, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                'antigravity', export_dir=export_dir
            )
        conv['datastore'] = current_label
        conv['installation'] = str(current_path)
        idx = records_total
        implicit = conv.get('source') == 'antigravity-implicit'
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        records_total += 1
        if implicit:
            implicit_total += 1
        else:
            convs_total += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    try:
        for idx, (label, path) in enumerate(datastores):
            print(f"📂 Processing: {label} ({path})")

            host = '127.0.0.1'
            port = None
            csrf = None
            ls_proc = None
            if not arg_no_ls:
                host, port, csrf, ls_proc = acquire_server_endpoint(
                    path,
                    ls_binary=arg_ls_binary,
                    verbose=not warned_missing_ls,
                )
                if ls_proc is not None:
                    launched_procs.append((path, ls_proc))
                elif port is None:
                    warned_missing_ls = True

            current_label = label
            current_path = path
            before_convs, before_implicit = convs_total, implicit_total
            _convs, _implicit, stats = extract_antigravity_store(
                path,
                port=port,
                csrf_token=csrf,
                use_api=port is not None,
                level=arg_level,
                verbose=True,
                host=host,
                db_records=db_records,
                history_records=history_records,
                on_conversation=_stream_conv,
            )
            nc = convs_total - before_convs
            ni = implicit_total - before_implicit
            per_store[label] = (nc, ni, stats)

            if nc or ni or stats.get('summaries'):
                print(
                    f"   🧠 {stats.get('summaries', 0)} summaries, "
                    f"{stats.get('bodies', 0)} encrypted bodies, "
                    f"{stats.get('implicit', 0)} implicit traces, "
                    f"{stats.get('brain_artifacts', 0)} brain artifacts"
                )
                print(
                    f"      → {nc} conversation records "
                    f"({stats.get('via_api', 0)} via API, "
                    f"{stats.get('via_transcript', 0)} via transcript logs, "
                    f"{stats.get('via_fts', 0)} via SQLite FTS, "
                    f"{stats.get('placeholder_resolved', 0)} placeholders resolved), "
                    f"{ni} implicit records"
                )
            else:
                print("   ⚠️  No Antigravity data found here")

        print()
        print("=" * 80)
        print("EXTRACTION COMPLETE")
        print("=" * 80)
        print(f"Total records: {records_total:,}")

        if not records_total:
            print("No records found!")
            return

        via_api_total = sum(s.get('via_api', 0) for _, _, s in per_store.values())
        via_tr_total = sum(s.get('via_transcript', 0) for _, _, s in per_store.values())
        via_fts_total = sum(s.get('via_fts', 0) for _, _, s in per_store.values())
        print(f"Conversation records: {convs_total:,}")
        print(f"Implicit records: {implicit_total:,}")
        print(f"Decrypted via LanguageServer API: {via_api_total:,}")
        print(f"Extracted via transcript logs: {via_tr_total:,}")
        print(f"Extracted via SQLite FTS: {via_fts_total:,}")
        print()

        print("Breakdown by datastore:")
        for label, (nc, ni, st) in sorted(per_store.items(), key=lambda x: -x[1][0]):
            surf = st.get('surface', 'antigravity')
            print(f"  {label:20} [{surf:18}] {nc:5,} conversations, {ni:5,} implicit")
        print()

        meta_payload = None
        if db_records or history_records:
            meta_payload = {'source': 'antigravity'}
            if db_records:
                meta_payload['databases'] = db_records
            if history_records:
                meta_payload['cli_history'] = history_records

        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                'antigravity', export_dir=export_dir
            )
        print(f"Total conversations: {convs_total:,}")
        print(f"✅ Saved {records_total} chat record(s) to {chats_dir}")
        print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
        if meta_payload:
            meta_path = write_json_file(run_dir / 'db_metadata.json', meta_payload)
            print(f"   DB/CLI metadata: {meta_path}")
    finally:
        # Clean up any standalone language servers we launched ourselves.
        for store_path, proc in launched_procs:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            except OSError:
                pass
            try:
                (Path(store_path) / 'daemon'
                 / f'ls_{os.getpid()}.standalone.log').unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == '__main__':
    from extraction_helpers import ensure_unicode_stdio
    ensure_unicode_stdio()
    main()
