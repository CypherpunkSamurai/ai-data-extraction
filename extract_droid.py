#!/usr/bin/env python3
"""
Extract ALL Droid CLI / Factory session data
Includes: messages, tool use/results, thinking blocks, todo snapshots,
compaction summaries, and per-session settings metadata.
"""

import json
import re
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    iter_text_lossless,
    make_chats_run_dir,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_record,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(text):
    if not isinstance(text, str):
        return text
    return ANSI_RE.sub("", text)


def extract_text_content(content):
    if isinstance(content, str):
        return strip_ansi(content)

    if isinstance(content, dict):
        if content.get("text"):
            return strip_ansi(content["text"])
        return strip_ansi(json.dumps(content, ensure_ascii=False))

    if not isinstance(content, list):
        return "" if content is None else strip_ansi(str(content))

    parts = []
    for item in content:
        if isinstance(item, str):
            parts.append(strip_ansi(item))
        elif isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
            parts.append(strip_ansi(item["text"]))
        elif isinstance(item, dict):
            parts.append(strip_ansi(json.dumps(item, ensure_ascii=False)))

    return "\n".join(parts)


def find_droid_sessions():
    sessions_dir = Path.home() / ".factory" / "sessions"
    if not sessions_dir.exists():
        return None
    return sessions_dir


def load_settings(settings_file):
    if not settings_file.exists():
        return None

    try:
        data = json.loads(read_text_lossless(settings_file))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def normalize_droid_message(entry):
    message = entry.get("message", {})
    if not isinstance(message, dict):
        return {}
    role = message.get("role")
    content_items = message.get("content", [])

    if not isinstance(content_items, list):
        content_items = [{"type": "text", "text": content_items}] if isinstance(content_items, str) else [content_items] if content_items else []

    text_parts = []
    thinking_parts = []
    tool_uses = []
    tool_results = []
    other_items = []

    for item in content_items:
        if not isinstance(item, dict):
            if isinstance(item, str):
                text_parts.append(strip_ansi(item))
            else:
                other_items.append(item)
            continue

        item_type = item.get("type")
        if item_type == "text" and item.get("text"):
            text_parts.append(strip_ansi(item["text"]))
        elif item_type == "thinking" and item.get("thinking"):
            thinking_parts.append(strip_ansi(item["thinking"]))
        elif item_type == "tool_use":
            tool_uses.append({
                "id": item.get("id"),
                "name": item.get("name"),
                "input": item.get("input"),
            })
        elif item_type == "tool_result":
            tr = {
                "tool_use_id": item.get("tool_use_id"),
                "content": extract_text_content(item.get("content")),
            }
            if item.get("is_error") is not None:
                tr["is_error"] = bool(item.get("is_error"))
            if isinstance(item.get("content"), (dict, list)):
                tr["raw_content"] = item.get("content")
            tool_results.append(tr)
        else:
            other_items.append(item)

    normalized = {
        "role": role,
        "content": "\n".join(text_parts),
        "timestamp": entry.get("timestamp"),
        "message_id": entry.get("id"),
        "parent_id": entry.get("parentId"),
    }

    if message.get("model"):
        normalized["model"] = message["model"]

    if message.get("usage"):
        normalized["usage"] = message["usage"]

    if message.get("visibility"):
        normalized["visibility"] = message.get("visibility")

    if message.get("openaiMessageId"):
        normalized["openai_message_id"] = message.get("openaiMessageId")

    if message.get("openaiPhase"):
        normalized["openai_phase"] = message.get("openaiPhase")

    if thinking_parts:
        normalized["thinking"] = "\n\n".join(thinking_parts)

    if tool_uses:
        normalized["tool_uses"] = tool_uses

    if tool_results:
        normalized["tool_results"] = tool_results

    if other_items:
        normalized["other_items"] = other_items

    return normalized


def extract_droid_sessions(on_conversation=None):
    sessions_dir = find_droid_sessions()
    if not sessions_dir:
        return []

    conversations = []
    jsonl_files = sorted(sessions_dir.rglob("*.jsonl"))

    for jsonl_file in jsonl_files:
        try:
            session_id = jsonl_file.stem
            settings_file = jsonl_file.with_suffix(".settings.json")
            settings = load_settings(settings_file)

            messages = []
            todo_states = []
            compaction_states = []
            extra_events = []
            session_title = None
            session_display_title = None
            session_owner = None
            session_cwd = None
            session_version = None
            session_type = None
            mission_id = None
            calling_session_id = None
            calling_tool_use_id = None
            is_manual_title = None

            for line in iter_text_lossless(jsonl_file):
                if not line.strip():
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not isinstance(obj, dict):
                    continue
                entry_type = obj.get("type")

                if entry_type == "session_start":
                    session_id = obj.get("id", session_id)
                    session_title = obj.get("title")
                    session_display_title = obj.get("sessionTitle")
                    session_owner = obj.get("owner")
                    session_version = obj.get("version")
                    session_cwd = obj.get("cwd")
                    session_type = obj.get("decompSessionType")
                    mission_id = obj.get("decompMissionId")
                    calling_session_id = obj.get("callingSessionId")
                    calling_tool_use_id = obj.get("callingToolUseId")
                    is_manual_title = obj.get("isSessionTitleManuallySet")

                elif entry_type == "message":
                    normalized = normalize_droid_message(obj)
                    if (normalized.get("content") or normalized.get("thinking")
                            or normalized.get("tool_uses") or normalized.get("tool_results")
                            or normalized.get("other_items")):
                        messages.append(normalized)

                elif entry_type == "todo_state":
                    todo_states.append({
                        "timestamp": obj.get("timestamp"),
                        "message_index": obj.get("messageIndex"),
                        "todos": obj.get("todos"),
                    })

                elif entry_type == "compaction_state":
                    compaction_states.append({
                        "timestamp": obj.get("timestamp"),
                        "summary_text": obj.get("summaryText"),
                    })

                else:
                    extra_events.append(obj)

            if not messages and not extra_events:
                continue

            conversation = {
                "messages": messages,
                "source": "droid",
                "session_id": session_id,
                "project_path": session_cwd,
                "source_file": str(jsonl_file),
            }

            if settings and settings.get("model"):
                conversation["model"] = settings["model"]

            if calling_session_id:
                conversation["subagent"] = True

            if session_title:
                conversation["session_title"] = session_title

            if session_display_title:
                conversation["session_display_title"] = session_display_title

            if session_owner:
                conversation["session_owner"] = session_owner

            if session_version is not None:
                conversation["session_version"] = session_version

            if session_type:
                conversation["session_type"] = session_type

            if mission_id:
                conversation["mission_id"] = mission_id

            if calling_session_id:
                conversation["calling_session_id"] = calling_session_id

            if calling_tool_use_id:
                conversation["calling_tool_use_id"] = calling_tool_use_id

            if is_manual_title is not None:
                conversation["manual_title"] = is_manual_title

            if todo_states:
                conversation["todo_states"] = todo_states

            if compaction_states:
                conversation["compaction_states"] = compaction_states

            if extra_events:
                conversation["events"] = extra_events

            if settings:
                conversation["settings"] = settings

                if settings.get("model"):
                    conversation["model"] = settings.get("model")

                if settings.get("providerLock"):
                    conversation["provider_lock"] = settings.get("providerLock")

                if settings.get("reasoningEffort"):
                    conversation["reasoning_effort"] = settings.get("reasoningEffort")

                if settings.get("interactionMode"):
                    conversation["interaction_mode"] = settings.get("interactionMode")

                if settings.get("autonomyMode"):
                    conversation["autonomy_mode"] = settings.get("autonomyMode")

                if settings.get("autonomyLevel"):
                    conversation["autonomy_level"] = settings.get("autonomyLevel")

                if settings.get("tokenUsage"):
                    conversation["token_usage"] = settings.get("tokenUsage")

                if settings.get("tags"):
                    conversation["tags"] = settings.get("tags")

                conversation["settings_file"] = str(settings_file)

            if on_conversation is not None:
                on_conversation(conversation)
            else:
                conversations.append(conversation)

        except Exception as e:
            print(f"Error processing {jsonl_file}: {e}")
            continue

    return conversations


def main():
    export_dir = parse_export_dir_arg("droid")
    print("=" * 80)
    print("DROID CLI SESSION EXTRACTION")
    print("=" * 80)
    print()

    print("🔍 Searching for Droid sessions...")
    sessions_dir = find_droid_sessions()

    if not sessions_dir:
        print("❌ No Droid sessions directory found!")
        print(f"   Expected: {Path.home() / '.factory' / 'sessions'}")
        return

    print(f"✅ Found sessions directory: {sessions_dir}")
    print()

    run_dir = None
    chats_dir = None
    used_ids = set()

    stats_total = 0
    total_messages = 0
    user_messages = 0
    assistant_messages = 0
    with_tools = 0
    with_thinking = 0
    with_settings = 0
    total_bytes = 0

    def _stream_conv(conv):
        nonlocal run_dir, chats_dir, stats_total, total_messages
        nonlocal user_messages, assistant_messages, with_tools
        nonlocal with_thinking, with_settings, total_bytes
        if run_dir is None:
            run_dir, chats_dir = make_chats_run_dir(
                "droid", export_dir=export_dir
            )
        idx = stats_total
        msgs = conv.get("messages", [])
        total_messages += len(msgs)
        user_messages += sum(1 for m in msgs if m.get("role") == "user")
        assistant_messages += sum(1 for m in msgs if m.get("role") == "assistant")
        if any("tool_uses" in m or "tool_results" in m for m in msgs):
            with_tools += 1
        if any("thinking" in m for m in msgs):
            with_thinking += 1
        if "settings" in conv:
            with_settings += 1
        _, chat_file, meta_file = write_chat_record(
            chats_dir, conv, index=idx, used_ids=used_ids
        )
        stats_total += 1
        total_bytes += chat_file.stat().st_size + meta_file.stat().st_size

    extract_droid_sessions(on_conversation=_stream_conv)

    if stats_total == 0:
        print("❌ No Droid sessions found!")
        return

    print(f"Total conversations: {stats_total:,}")

    print(f"Total messages: {total_messages:,}")
    print(f"User messages: {user_messages:,}")
    print(f"Assistant messages: {assistant_messages:,}")
    print(f"With tool use/results: {with_tools:,}")
    print(f"With reasoning/thinking: {with_thinking:,}")
    print(f"With settings metadata: {with_settings:,}")
    print()

    if run_dir is None:
        run_dir, chats_dir = make_chats_run_dir(
            "droid", export_dir=export_dir
        )

    print(f"✅ Saved {stats_total} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024 / 1024:.2f} MB")
    print("   Format: per-chat JSON + metadata.json")


if __name__ == "__main__":
    ensure_unicode_stdio()
    main()
