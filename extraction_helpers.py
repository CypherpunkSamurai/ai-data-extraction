#!/usr/bin/env python3
"""Shared helpers for the extractors.

Output stays in this project's native format: per-chat JSON files under
``<export_dir>/<readable_time>/chats/<chat_id>.json`` alongside companion
``<chat_id>.metadata.json`` files (default ``--export_dir``:
``<cwd>/export/<agent_id>/``). This is deliberately not the HF-traces layout.

The decoding helpers are lossless for valid text: BOM sniffing, UTF-8 first,
WHATWG replacement for undecodable bytes, and lone-surrogate sanitization on
write.
"""

import codecs
import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

_UNSAFE_LINE_SEP_RE = re.compile('[\u2028\u2029\u0085\u000b\u000c\u001c\u001d\u001e]')
_SAFE_CHAT_ID_RE = re.compile(r'[^A-Za-z0-9._-]+')
_WINDOWS_RESERVED_NAMES = frozenset({
    'con', 'prn', 'aux', 'nul',
    *(f'com{i}' for i in range(1, 10)),
    *(f'lpt{i}' for i in range(1, 10)),
})
_CHAT_ID_KEYS = (
    'session_id',
    'composer_id',
    'chat_id',
    'task_id',
    'cascade_id',
    'trajectory_id',
    'tab_id',
    'conversation_id',
    'share_id',
    'id',
    'store_key',
)

_BOMS = (
    (codecs.BOM_UTF32_BE, 'utf-32'),
    (codecs.BOM_UTF32_LE, 'utf-32'),
    (codecs.BOM_UTF16_BE, 'utf-16'),
    (codecs.BOM_UTF16_LE, 'utf-16'),
    (codecs.BOM_UTF8, 'utf-8-sig'),
)


def _escape_line_seps(s):
    if _UNSAFE_LINE_SEP_RE.search(s):
        return _UNSAFE_LINE_SEP_RE.sub(
            lambda m: '\\u%04x' % ord(m.group()), s)
    return s


def _sanitize_str(s):
    if not isinstance(s, str) or not s or s.isascii():
        return s
    try:
        s.encode('utf-8')
        return s
    except UnicodeEncodeError:
        return s.encode('utf-8', 'surrogatepass').decode('utf-8', 'replace')


def sanitize_unicode(obj):
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, dict):
        return {_sanitize_str(k): sanitize_unicode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_unicode(v) for v in obj]
    return obj


def dumps_unicode(obj, **kwargs):
    raw = json.dumps(obj, ensure_ascii=False, **kwargs)
    try:
        raw.encode('utf-8')
    except UnicodeEncodeError:
        raw = json.dumps(sanitize_unicode(obj), ensure_ascii=False, **kwargs)
    return _escape_line_seps(raw)


def ensure_unicode_stdio():
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            reconfigure = getattr(stream, 'reconfigure', None)
            if callable(reconfigure):
                reconfigure(encoding='utf-8', errors='replace')
        except (ValueError, OSError, AttributeError):
            pass


def decode_bytes_lossless(data, encoding=None):
    if encoding:
        return data.decode(encoding)
    for bom, enc in _BOMS:
        if data.startswith(bom):
            return data.decode(enc, errors='replace')
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        pass
    return data.decode('utf-8', errors='replace')


def read_text_lossless(path, encoding=None):
    with _open_read_retry(Path(path)) as f:
        return decode_bytes_lossless(f.read(), encoding=encoding)


def _sniff_encoding(head):
    """Return the encoding implied by a file's leading bytes (or UTF-8)."""
    for bom, enc in _BOMS:
        if head.startswith(bom):
            return enc
    return 'utf-8'


def _open_read_retry(path, retries=3):
    """Open *path* for reading, retrying transient Windows share violations.

    Another tool may briefly hold an exclusive handle on a live session file.
    Retrying a few times (without threads) avoids crashing the whole run while
    keeping the read strictly non-mutating.
    """
    for attempt in range(retries):
        try:
            return open(path, 'rb')
        except (PermissionError, BlockingIOError):
            if attempt == retries - 1:
                raise
            time.sleep(0.02 * (attempt + 1))


def iter_text_lossless(path, encoding=None):
    """Yield decoded lines from *path* one at a time, streaming from disk.

    Unlike :func:`read_text_lossless` this never holds the whole file in RAM.
    BOM sniffing reads only a small prefix and ``TextIOWrapper`` decodes
    incrementally, so UTF-16/UTF-32 sources work too. A partially written final
    line may be yielded; JSONL consumers skip malformed records.
    """
    raw = _open_read_retry(Path(path))
    try:
        enc = encoding or _sniff_encoding(raw.read(4))
        raw.seek(0)
    except BaseException:
        raw.close()
        raise
    with raw, io.TextIOWrapper(
        raw, encoding=enc, errors='replace', newline=''
    ) as fh:
        for line in fh:
            yield line


def iter_jsonl_lossless(path, encoding=None):
    """Yield parsed JSON objects from a JSONL file, streaming line by line.

    Malformed or partially written records (common while the source tool is
    actively appending) are skipped instead of crashing the extraction.
    """
    for line in iter_text_lossless(path, encoding=encoding):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (ValueError, TypeError):
            continue
        yield obj


def default_export_dir(agent_id):
    """Return default export folder: <cwd>/export/<agent_id>/."""
    return Path.cwd() / 'export' / agent_id


def resolve_export_dir(agent_id, export_dir=None):
    """Resolve export directory to ``export_dir`` if given, else default."""
    if export_dir:
        return Path(export_dir)
    return default_export_dir(agent_id)


def parse_export_dir_arg(agent_id, argv=None):
    """Parse ``--export_dir`` for extractors without custom CLI flags."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--export_dir', '--export-dir',
        default=None,
        help=f'Export folder path (default: <cwd>/export/{agent_id}/)',
    )
    args = parser.parse_args(argv)
    return resolve_export_dir(agent_id, args.export_dir)


def write_conversations(conversations, prefix, base_dir=None,
                        filename=None, agent_id=None):
    """Write conversations as native-format JSONL and return the output path."""
    output_dir = (
        Path(base_dir)
        if base_dir is not None
        else default_export_dir(agent_id or prefix)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_conversations_{timestamp}.jsonl'
    output_file = output_dir / filename
    with open(output_file, 'w', encoding='utf-8', errors='replace') as f:
        for conv in conversations:
            f.write(dumps_unicode(conv) + '\n')
    return output_file


def _stream_json_to_file(path, data, indent=2):
    """Stream JSON cleanly to UTF-8 file without holding full string in RAM."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = json.JSONEncoder(ensure_ascii=False, indent=indent)
    try:
        with open(out_path, 'w', encoding='utf-8', errors='strict') as f:
            for chunk in encoder.iterencode(data):
                f.write(_escape_line_seps(chunk))
            f.write('\n')
    except UnicodeEncodeError:
        with open(out_path, 'w', encoding='utf-8', errors='replace') as f:
            for chunk in encoder.iterencode(sanitize_unicode(data)):
                f.write(_escape_line_seps(chunk))
            f.write('\n')
    return out_path


def write_db_metadata(output_file, metadata):
    """Write companion ``<output_stem>.metadata.json`` for DB-extracted metadata."""
    if not metadata:
        return None
    return _stream_json_to_file(Path(output_file).with_suffix('.metadata.json'), metadata, indent=2)


def write_json_file(path, data):
    """Write a JSON document with lossless UTF-8 encoding."""
    return _stream_json_to_file(path, data, indent=2)


def format_readable_time(dt=None):
    """Return a filesystem-safe human-readable timestamp directory name."""
    return (dt or datetime.now()).strftime('%Y-%m-%d_%H-%M-%S')


def safe_chat_id(conv, index=0, used_ids=None):
    """Derive a unique, filesystem-safe ``chat_id`` from a conversation dict."""
    raw_id = None
    if isinstance(conv, dict):
        for key in _CHAT_ID_KEYS:
            val = conv.get(key)
            if isinstance(val, (str, int)) and not isinstance(val, bool):
                text = str(val).strip()
                if text:
                    raw_id = text
                    break
        if not raw_id:
            for nested_key, id_key in (
                ('store_metadata', 'agentId'),
                ('thread_metadata', 'id'),
                ('db_metadata', 'id'),
            ):
                nested = conv.get(nested_key)
                if isinstance(nested, dict):
                    val = nested.get(id_key)
                    if isinstance(val, (str, int)) and not isinstance(val, bool):
                        text = str(val).strip()
                        if text:
                            raw_id = text
                            break
        if not raw_id:
            source_file = conv.get('source_file')
            if isinstance(source_file, str) and source_file.strip():
                raw_id = Path(source_file).stem

    cleaned = _SAFE_CHAT_ID_RE.sub('_', raw_id or '')
    cleaned = re.sub(r'_+', '_', cleaned).strip('._-')
    if not cleaned:
        cleaned = f'chat_{index + 1:05d}'
    cleaned = cleaned[:120].rstrip('._-') or f'chat_{index + 1:05d}'
    if cleaned.lower() in _WINDOWS_RESERVED_NAMES:
        cleaned = f'chat_{cleaned}'

    if used_ids is not None:
        candidate = cleaned
        suffix = 2
        while candidate.lower() in used_ids:
            candidate = f'{cleaned}_{suffix}'
            suffix += 1
        used_ids.add(candidate.lower())
        return candidate
    return cleaned


def build_chat_metadata(conv, chat_id, extra_meta=None):
    """Build per-chat metadata JSON from a conversation object."""
    meta = {'chat_id': chat_id}
    if isinstance(conv, dict):
        msgs = conv.get('messages')
        for key, value in conv.items():
            if key == 'messages':
                continue
            meta[key] = value
        if isinstance(msgs, list) and 'message_count' not in meta:
            meta['message_count'] = len(msgs)
    if extra_meta:
        existing_db_meta = meta.get('db_metadata')
        if isinstance(existing_db_meta, dict) and isinstance(extra_meta, dict):
            merged = dict(existing_db_meta)
            merged.update(extra_meta)
            meta['db_metadata'] = merged
        else:
            meta['db_metadata'] = extra_meta
    return meta


def make_chats_run_dir(agent_id, export_dir=None, readable_time=None):
    """Create and return ``(run_dir, chats_dir)`` under resolved export_dir."""
    base_dir = resolve_export_dir(agent_id, export_dir)
    run_stamp = readable_time or format_readable_time()
    run_dir = base_dir / run_stamp
    if readable_time is None and run_dir.exists():
        suffix = 2
        while (base_dir / f'{run_stamp}_{suffix}').exists():
            suffix += 1
        run_dir = base_dir / f'{run_stamp}_{suffix}'
    chats_dir = run_dir / 'chats'
    chats_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, chats_dir


def write_chat_record(chats_dir, conv, index=0, used_ids=None,
                      extra_meta=None, chat_id=None):
    """Write ``<chat_id>.json`` and ``<chat_id>.metadata.json`` in ``chats_dir``."""
    cid = chat_id or safe_chat_id(conv, index=index, used_ids=used_ids)
    chats_path = Path(chats_dir)
    chats_path.mkdir(parents=True, exist_ok=True)
    chat_file = chats_path / f'{cid}.json'
    meta_file = chats_path / f'{cid}.metadata.json'
    write_json_file(chat_file, conv)
    meta = build_chat_metadata(conv, cid, extra_meta=extra_meta)
    write_json_file(meta_file, meta)
    return cid, chat_file, meta_file


def write_chat_exports(conversations, agent_id, export_dir=None,
                       db_metadata=None, chat_metadata_fn=None,
                       readable_time=None):
    """Write per-chat JSON and metadata files under ``<export_dir>/<time>/chats/``.

    Returns ``(run_dir, chats_dir, written)`` where ``written`` is a list of
    ``(chat_id, chat_file, meta_file)`` tuples.
    """
    run_dir, chats_dir = make_chats_run_dir(
        agent_id, export_dir=export_dir, readable_time=readable_time
    )
    used_ids = set()
    written = []
    for idx, conv in enumerate(conversations):
        extra_meta = chat_metadata_fn(conv) if callable(chat_metadata_fn) else None
        written.append(
            write_chat_record(
                chats_dir,
                conv,
                index=idx,
                used_ids=used_ids,
                extra_meta=extra_meta,
            )
        )
    if db_metadata:
        write_json_file(run_dir / 'db_metadata.json', db_metadata)
    return run_dir, chats_dir, written
