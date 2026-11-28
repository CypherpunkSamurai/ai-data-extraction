#!/usr/bin/env python3
"""
ULTIMATE Cursor extraction - EVERY VERSION, EVERY FORMAT:
1. Chat mode (workspace ItemTable - workbench.panel.aichat)
2. aiService (OLD format - pre-v0.43 prompts/generations)
3. Workspace composers (composer.composerData in workspace ItemTable)
4. Global composers inline (composerData.conversation[] in global cursorDiskKV)
5. Global composers separate (bubbleId:{composer}:{bubble} in global cursorDiskKV)

This gets EVERYTHING from v0.2 through v2.0+

LIMITATIONS:
- aiService (old format): Assistant responses are not persisted, only summaries
- Model information: Only available for conversations with modelConfig stored
  in composerData. Older conversations may not have model information.
"""

import json
import os
import platform
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    make_chats_run_dir,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_record,
    write_json_file,
)


def find_cursor_installations():
    """Find all Cursor installation directories"""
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

    for base_dir in base_dirs:
        if not base_dir.exists():
            continue

        cursor_dir = base_dir / 'Cursor'
        if cursor_dir.exists():
            locations.append(cursor_dir)

    return list(set(locations))


def _extract_code_context(selections):
    ctx = []
    for sel in selections or []:
        if not isinstance(sel, dict):
            continue
        uri = sel.get('uri')
        if isinstance(uri, dict) and 'fsPath' in uri:
            ctx.append({
                'file': uri['fsPath'],
                'code': sel.get('text', sel.get('rawText', '')),
                'range': sel.get('range'),
            })
    return ctx


def _populate_assistant_bubble_fields(msg, bubble_data):
    """Attach model, thinking, code blocks, diffs and tool metadata from a bubble."""
    if 'modelId' in bubble_data:
        msg['model'] = bubble_data['modelId']
    elif 'model' in bubble_data:
        msg['model'] = bubble_data['model']
    elif 'modelName' in bubble_data:
        msg['model'] = bubble_data['modelName']

    if bubble_data.get('createdAt') is not None:
        msg['timestamp'] = bubble_data['createdAt']

    if bubble_data.get('thinking'):
        msg['thinking'] = bubble_data['thinking']

    if bubble_data.get('toolFormerData'):
        msg['tool_former_data'] = bubble_data['toolFormerData']

    if 'codeBlocks' in bubble_data and bubble_data['codeBlocks']:
        msg['code_blocks'] = bubble_data['codeBlocks']

    if 'suggestedCodeBlocks' in bubble_data and bubble_data['suggestedCodeBlocks']:
        msg['suggested_code_blocks'] = bubble_data['suggestedCodeBlocks']

    if 'diffHistories' in bubble_data and bubble_data['diffHistories']:
        msg['diff_histories'] = bubble_data['diffHistories']

    if 'toolResults' in bubble_data and bubble_data['toolResults']:
        msg['tool_results'] = bubble_data['toolResults']


def _load_workspace_json(db_path):
    ws_file = Path(db_path).parent / 'workspace.json'
    if not ws_file.exists():
        return None
    try:
        return json.loads(read_text_lossless(ws_file))
    except (json.JSONDecodeError, OSError):
        return None


def extract_aiservice_conversations(db_path, workspace_id, db_records=None,
                                    on_conversation=None):
    """Extract OLD Cursor format (pre-v0.43) aiService prompts and generations"""
    conversations = []
    conn = None

    try:
        conn = sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()

        cursor.execute("SELECT value FROM ItemTable WHERE key = 'aiService.prompts'")
        prompts_result = cursor.fetchone()

        cursor.execute("SELECT value FROM ItemTable WHERE key = 'aiService.generations'")
        gens_result = cursor.fetchone()

        if prompts_result or gens_result:
            prompts = json.loads(prompts_result[0]) if prompts_result else []
            generations = json.loads(gens_result[0]) if gens_result else []

            max_len = max(len(prompts), len(generations))

            for i in range(max_len):
                messages = []

                if i < len(prompts):
                    prompt = prompts[i]
                    messages.append({
                        'role': 'user',
                        'content': prompt.get('text', ''),
                        'command_type': prompt.get('commandType'),
                    })

                if i < len(generations):
                    gen = generations[i]
                    msg = {
                        'role': 'assistant',
                        'content': gen.get('text', gen.get('message', '')),
                    }
                    if 'model' in gen:
                        msg['model'] = gen['model']
                    elif 'modelId' in gen:
                        msg['model'] = gen['modelId']

                    messages.append(msg)

                if messages:
                    model = None
                    if i < len(generations):
                        gen = generations[i]
                        if isinstance(gen, dict):
                            model = gen.get('model') or gen.get('modelId') or gen.get('modelName')

                    for msg in messages:
                        if isinstance(msg, dict) and msg.get('role') == 'assistant' and model and not msg.get('model'):
                            msg['model'] = model

                    conv = {
                        'messages': messages,
                        'source': 'cursor-aiservice',
                        'workspace_id': workspace_id,
                    }
                    if model:
                        conv['model'] = model

                    if on_conversation is not None:
                        on_conversation(conv)
                    else:
                        conversations.append(conv)

            if db_records is not None:
                db_records.append({
                    'db_path': str(db_path),
                    'source': 'cursor-aiservice',
                    'workspace_id': workspace_id,
                    'prompts_count': len(prompts),
                    'generations_count': len(generations),
                })

    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    return conversations


def extract_workspace_composers(db_path, workspace_id, db_records=None,
                                on_conversation=None):
    """Extract workspace-specific composer data (pre-migration to global storage)"""
    conversations = []
    conn = None

    try:
        conn = sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()

        cursor.execute("SELECT value FROM ItemTable WHERE key = 'composer.composerData'")
        result = cursor.fetchone()

        if result:
            data = json.loads(result[0])

            if isinstance(data, dict) and 'allComposers' in data:
                all_composers = data['allComposers']
                composer_metas = []

                if isinstance(all_composers, list):
                    for composer_data in all_composers:
                        if not isinstance(composer_data, dict):
                            continue

                        messages = []
                        code_contexts = []
                        diffs = []

                        conversation = composer_data.get('conversation', [])

                        for bubble in conversation:
                            bubble_type = bubble.get('type')
                            text = bubble.get('text', '')

                            if bubble_type == 1:  # User
                                msg = {
                                    'role': 'user',
                                    'content': text,
                                }
                                if bubble.get('createdAt') is not None:
                                    msg['timestamp'] = bubble['createdAt']

                                context = bubble.get('context', {})
                                if isinstance(context, dict):
                                    ctx = _extract_code_context(
                                        context.get('selections') or context.get('fileSelections')
                                    )
                                    if ctx:
                                        msg['code_context'] = ctx
                                        code_contexts.extend(ctx)

                                messages.append(msg)

                            elif bubble_type == 2:  # AI
                                msg = {
                                    'role': 'assistant',
                                    'content': text,
                                }
                                _populate_assistant_bubble_fields(msg, bubble)
                                if msg.get('suggested_code_blocks'):
                                    diffs.extend(msg['suggested_code_blocks'])
                                if msg.get('diff_histories'):
                                    diffs.extend(msg['diff_histories'])

                                messages.append(msg)

                            elif (
                                bubble_type == 3
                                or str(bubble_type).lower() == 'system'
                                or str(bubble.get('role') or '').lower() == 'system'
                                or text
                            ):
                                msg = {
                                    'role': (
                                        'system'
                                        if (
                                            bubble_type == 3
                                            or str(bubble_type).lower() == 'system'
                                            or str(bubble.get('role') or '').lower() == 'system'
                                        )
                                        else str(bubble.get('role') or 'assistant')
                                    ),
                                    'content': text,
                                    'bubble_type': bubble_type,
                                }
                                if bubble.get('createdAt') is not None:
                                    msg['timestamp'] = bubble['createdAt']
                                _populate_assistant_bubble_fields(msg, bubble)
                                messages.append(msg)

                        extra_composer_meta = {
                            k: v for k, v in composer_data.items() if k != 'conversation'
                        }
                        if extra_composer_meta:
                            composer_metas.append(extra_composer_meta)

                        if messages:
                            model = (composer_data.get('modelConfig') or {}).get('modelName')

                            for msg in messages:
                                if isinstance(msg, dict) and msg.get('role') == 'assistant':
                                    if model and not msg.get('model'):
                                        msg['model'] = model

                            conv = {
                                'messages': messages,
                                'source': 'cursor-workspace-composer',
                                'composer_id': composer_data.get('composerId'),
                                'name': composer_data.get('name', 'Untitled'),
                                'workspace_id': workspace_id,
                                'model': model,
                                'has_code_context': len(code_contexts) > 0,
                                'has_diffs': len(diffs) > 0,
                            }
                            if on_conversation is not None:
                                on_conversation(conv)
                            else:
                                conversations.append(conv)

                if db_records is not None and composer_metas:
                    db_records.append({
                        'db_path': str(db_path),
                        'source': 'cursor-workspace-composer',
                        'workspace_id': workspace_id,
                        'workspace': _load_workspace_json(db_path),
                        'composers': composer_metas,
                    })

    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    return conversations


def extract_chat_mode(db_path, workspace_id, db_records=None, on_conversation=None):
    """Extract Chat mode conversations"""
    conversations = []
    conn = None

    try:
        conn = sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT value FROM ItemTable WHERE key = 'workbench.panel.aichat.view.aichat.chatdata'"
        )
        result = cursor.fetchone()

        if result:
            data = json.loads(result[0])
            tab_metas = []
            if 'tabs' in data:
                for tab in data['tabs']:
                    tab_extra = {k: v for k, v in tab.items() if k != 'bubbles'}
                    if tab_extra:
                        tab_metas.append(tab_extra)
                    if 'bubbles' in tab and len(tab['bubbles']) > 0:
                        messages = []
                        code_context = []
                        suggested_diffs = []

                        for bubble in tab['bubbles']:
                            bubble_type = bubble.get('type')
                            content = bubble.get('rawText', bubble.get('text', ''))

                            msg = {
                                'role': 'user' if bubble_type == 'user' else 'assistant',
                                'content': content,
                            }
                            if bubble.get('createdAt') is not None:
                                msg['timestamp'] = bubble['createdAt']
                            if bubble.get('thinking'):
                                msg['thinking'] = bubble['thinking']

                            if 'selections' in bubble and bubble['selections']:
                                ctx = _extract_code_context(bubble['selections'])
                                if ctx:
                                    msg['code_context'] = ctx
                                    code_context.extend(ctx)

                            if 'suggestedDiffs' in bubble and bubble['suggestedDiffs']:
                                msg['suggested_diffs'] = bubble['suggestedDiffs']
                                suggested_diffs.extend(bubble['suggestedDiffs'])

                            messages.append(msg)

                        if messages:
                            conv = {
                                'messages': messages,
                                'source': 'cursor-chat',
                                'chat_title': tab.get('chatTitle'),
                                'tab_id': tab.get('tabId'),
                                'workspace_id': workspace_id,
                                'has_code_context': len(code_context) > 0,
                                'has_diffs': len(suggested_diffs) > 0,
                            }
                            if on_conversation is not None:
                                on_conversation(conv)
                            else:
                                conversations.append(conv)

            if db_records is not None and tab_metas:
                db_records.append({
                    'db_path': str(db_path),
                    'source': 'cursor-chat',
                    'workspace_id': workspace_id,
                    'workspace': _load_workspace_json(db_path),
                    'tabs': tab_metas,
                })

    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    return conversations


def extract_bubbles_for_composer(cursor, composer_id):
    """Extract separate bubble storage for a composer"""
    bubbles = []

    try:
        rows = cursor.execute(
            "SELECT key, value FROM cursorDiskKV WHERE key >= ? AND key < ? ORDER BY rowid",
            (f'bubbleId:{composer_id}:', f'bubbleId:{composer_id};'),
        )

        for key, value in rows:
            if not value:
                continue

            try:
                bubble_data = json.loads(value)
                bubble_type = bubble_data.get('type')
                text = bubble_data.get('text', '')
                is_system_bubble = (
                    bubble_type == 3
                    or str(bubble_type).lower() == 'system'
                    or str(bubble_data.get('role') or '').lower() == 'system'
                )
                role = (
                    'user' if bubble_type == 1
                    else ('system' if is_system_bubble else 'assistant')
                )

                msg = {
                    'role': role,
                    'content': text,
                    'bubble_id': key.split(':')[2],
                }
                if bubble_data.get('createdAt') is not None:
                    msg['timestamp'] = bubble_data['createdAt']

                if bubble_type == 1:
                    sels = bubble_data.get('selections') or (
                        (bubble_data.get('context') or {}).get('selections')
                    )
                    ctx = _extract_code_context(sels)
                    if ctx:
                        msg['code_context'] = ctx

                elif bubble_type == 2 or is_system_bubble:
                    msg = {
                        'role': role,
                        'content': text,
                        'bubble_id': key.split(':')[2],
                    }
                    if bubble_data.get('createdAt') is not None:
                        msg['timestamp'] = bubble_data['createdAt']
                    _populate_assistant_bubble_fields(msg, bubble_data)

                if bubble_data.get('usageData'):
                    msg['usage_data'] = bubble_data['usageData']
                if bubble_data.get('subagent') is not None:
                    msg['subagent'] = bubble_data['subagent']
                if bubble_data.get('isAgentic') is not None:
                    msg['is_agentic'] = bubble_data['isAgentic']

                bubbles.append(msg)

            except json.JSONDecodeError:
                continue

    except Exception:
        pass

    return bubbles


def extract_global_composers(global_db_path, db_records=None, on_conversation=None):
    """Extract global composer data (both inline and separate storage)"""
    conversations = []
    conn = None

    try:
        conn = sqlite3.connect(Path(global_db_path).resolve().as_uri() + '?mode=ro', uri=True)
        cursor = conn.cursor()

        cursor.execute("SELECT key, value FROM cursorDiskKV WHERE key LIKE 'composerData:%'")
        results = cursor.fetchall()

        composer_metas = []
        for key, value in results:
            if not value:
                continue

            try:
                data = json.loads(value)
                composer_id = data.get('composerId', key.split(':')[1])

                messages = []
                code_contexts = []
                diffs = []

                inline_conversation = data.get('conversation', [])

                if inline_conversation and len(inline_conversation) > 0:
                    for bubble in inline_conversation:
                        bubble_type = bubble.get('type')
                        text = bubble.get('text', '')

                        if bubble_type == 1:
                            msg = {
                                'role': 'user',
                                'content': text,
                            }
                            if bubble.get('createdAt') is not None:
                                msg['timestamp'] = bubble['createdAt']

                            context = bubble.get('context', {})
                            if isinstance(context, dict):
                                ctx = _extract_code_context(
                                    context.get('selections') or context.get('fileSelections')
                                )
                                if ctx:
                                    msg['code_context'] = ctx
                                    code_contexts.extend(ctx)

                            messages.append(msg)

                        elif bubble_type == 2:
                            msg = {
                                'role': 'assistant',
                                'content': text,
                            }
                            _populate_assistant_bubble_fields(msg, bubble)
                            if msg.get('suggested_code_blocks'):
                                diffs.extend(msg['suggested_code_blocks'])
                            if msg.get('diff_histories'):
                                diffs.extend(msg['diff_histories'])

                            messages.append(msg)
                else:
                    messages = extract_bubbles_for_composer(cursor, composer_id)

                    for msg in messages:
                        if 'code_context' in msg:
                            code_contexts.extend(msg['code_context'])
                        if 'suggested_code_blocks' in msg:
                            diffs.extend(msg['suggested_code_blocks'])
                        if 'diff_histories' in msg:
                            diffs.extend(msg['diff_histories'])

                extra_meta = {k: v for k, v in data.items() if k != 'conversation'}
                if extra_meta:
                    composer_metas.append(extra_meta)

                if messages:
                    model = (data.get('modelConfig') or {}).get('modelName')

                    for msg in messages:
                        if isinstance(msg, dict) and msg.get('role') == 'assistant':
                            if model and not msg.get('model'):
                                msg['model'] = model

                    conv = {
                        'messages': messages,
                        'source': 'cursor-global-composer',
                        'composer_id': composer_id,
                        'name': data.get('name', 'Untitled'),
                        'status': data.get('status'),
                        'unified_mode': data.get('unifiedMode'),
                        'created_at': data.get('createdAt'),
                        'updated_at': data.get('lastUpdatedAt'),
                        'model': model,
                        'has_code_context': len(code_contexts) > 0,
                        'has_diffs': len(diffs) > 0,
                        'storage_type': 'inline' if inline_conversation else 'separate',
                    }
                    if on_conversation is not None:
                        on_conversation(conv)
                    else:
                        conversations.append(conv)

            except (json.JSONDecodeError, KeyError):
                continue

        if db_records is not None and composer_metas:
            db_records.append({
                'db_path': str(global_db_path),
                'source': 'cursor-global-composer',
                'composers': composer_metas,
            })

    except Exception as e:
        print(f"Error extracting global composers: {e}")
    finally:
        if conn is not None:
            conn.close()

    return conversations


def main():
    export_dir = parse_export_dir_arg('cursor')
    print("=" * 80)
    print("CURSOR ULTIMATE EXTRACTION - ALL VERSIONS (v0.2 - v2.0+)")
    print("=" * 80)
    print()

    installations = find_cursor_installations()

    if not installations:
        print("❌ No Cursor installations found!")
        return

    print(f"✅ Found {len(installations)} installation(s):")
    for inst in installations:
        print(f"   - {inst}")
    print()

    run_dir = None
    chats_dir = None
    used_ids = set()
    stats = defaultdict(int)
    db_records = []

    total_convs = 0
    total_messages = 0
    with_code = 0
    with_diffs = 0
    complete = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, total_convs, total_messages
        nonlocal with_code, with_diffs, complete, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir('cursor', export_dir=export_dir)
        msgs = conv.get('messages', [])
        idx = total_convs
        total_messages += len(msgs)
        if conv.get('has_code_context'):
            with_code += 1
        if conv.get('has_diffs'):
            with_diffs += 1
        if any(m.get('role') == 'assistant' for m in msgs):
            complete += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        total_convs += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    for installation in installations:
        print(f"📂 Processing: {installation}")

        workspace_storage = installation / 'User/workspaceStorage'
        if workspace_storage.exists():
            aiservice_count = 0
            workspace_composer_count = 0
            chat_count = 0

            for workspace in workspace_storage.iterdir():
                if workspace.is_dir() and workspace.name != 'ext-dev':
                    db_file = workspace / 'state.vscdb'
                    if db_file.exists():
                        before = total_convs
                        extract_aiservice_conversations(
                            db_file, workspace.name, db_records=db_records,
                            on_conversation=_stream_conv,
                        )
                        aiservice_count += total_convs - before

                        before = total_convs
                        extract_workspace_composers(
                            db_file, workspace.name, db_records=db_records,
                            on_conversation=_stream_conv,
                        )
                        workspace_composer_count += total_convs - before

                        before = total_convs
                        extract_chat_mode(
                            db_file, workspace.name, db_records=db_records,
                            on_conversation=_stream_conv,
                        )
                        chat_count += total_convs - before

            print(f"   ✅ aiService (old format): {aiservice_count} conversations")
            print(f"   ✅ Workspace composers: {workspace_composer_count} conversations")
            print(f"   ✅ Chat mode: {chat_count} conversations")
            stats['aiservice'] += aiservice_count
            stats['workspace_composer'] += workspace_composer_count
            stats['chat'] += chat_count

        global_storage = installation / 'User/globalStorage/state.vscdb'
        if global_storage.exists():
            before = total_convs
            inline_count = 0
            separate_count = 0

            def _stream_global(conv):
                nonlocal inline_count, separate_count
                if conv.get('storage_type') == 'inline':
                    inline_count += 1
                elif conv.get('storage_type') == 'separate':
                    separate_count += 1
                _stream_conv(conv)

            extract_global_composers(
                global_storage, db_records=db_records, on_conversation=_stream_global
            )
            global_count = total_convs - before

            print(f"   ✅ Global composers: {global_count} conversations")
            print(f"      - Inline storage: {inline_count}")
            print(f"      - Separate storage: {separate_count}")

            stats['global_composer'] += global_count
        else:
            print("   ⚠️  No global storage found")

    print()
    print("=" * 80)
    print("ULTIMATE EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Total conversations: {total_convs:,}")
    print(f"  aiService (v0.2-v0.43): {stats['aiservice']:,}")
    print(f"  Workspace composers (v0.43-v1.x): {stats['workspace_composer']:,}")
    print(f"  Global composers (v1.x-v2.0+): {stats['global_composer']:,}")
    print(f"  Chat mode (v0.x-v1.x): {stats['chat']:,}")

    if total_convs == 0:
        print("No conversations found!")
        return

    print(f"\nComplete conversations: {complete:,}")
    print(f"Total messages: {total_messages:,}")
    print(f"With code context: {with_code:,}")
    print(f"With diffs: {with_diffs:,}")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir('cursor', export_dir=export_dir)

    print(f"✅ Saved {total_convs} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")

    if db_records:
        meta_path = write_json_file(
            run_dir / 'db_metadata.json',
            {'source': 'cursor', 'databases': db_records},
        )
        print(f"   DB metadata: {meta_path}")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
