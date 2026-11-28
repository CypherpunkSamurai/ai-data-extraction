#!/usr/bin/env python3
"""
Extract ALL Continue AI assistant data
Includes: messages, tool calls, reasoning, context
"""

import json
from pathlib import Path

from extraction_helpers import (
    ensure_unicode_stdio,
    parse_export_dir_arg,
    read_text_lossless,
    write_chat_exports,
)


def extract_continue_sessions():
    """Extract all Continue sessions"""
    continue_dir = Path.home() / ".continue/sessions"

    if not continue_dir.exists():
        return []

    conversations = []

    for session_file in continue_dir.glob("*.json"):
        if session_file.name == "sessions.json":
            continue

        try:
            data = json.loads(read_text_lossless(session_file))

            if 'history' not in data:
                continue

            messages = []
            for item in data['history']:
                if not isinstance(item, dict) or 'message' not in item:
                    continue

                msg = item['message']
                if not isinstance(msg, dict):
                    continue
                role = msg.get('role')

                content_parts = msg.get('content', [])
                other_items = []
                if isinstance(content_parts, str):
                    content = content_parts
                elif isinstance(content_parts, list):
                    text_chunks = []
                    for c in content_parts:
                        if isinstance(c, dict) and c.get('type') == 'text':
                            text_chunks.append(c.get('text', ''))
                        elif isinstance(c, str):
                            text_chunks.append(c)
                        else:
                            other_items.append(c)
                    content = '\n'.join(text_chunks)
                else:
                    content = ''

                message = {
                    'role': role,
                    'content': content,
                }
                if other_items:
                    message['other_items'] = other_items

                ts = msg.get('timestamp') or item.get('timestamp')
                if ts is not None:
                    message['timestamp'] = ts
                if msg.get('model'):
                    message['model'] = msg['model']

                if 'toolCalls' in msg:
                    message['tool_calls'] = msg['toolCalls']

                if 'reasoning' in item and item['reasoning']:
                    if isinstance(item['reasoning'], dict):
                        message['reasoning'] = item['reasoning'].get('text', '')
                    elif isinstance(item['reasoning'], str):
                        message['reasoning'] = item['reasoning']

                if 'contextItems' in item and item['contextItems']:
                    message['context_items'] = item['contextItems']

                if 'toolCallStates' in item and isinstance(item['toolCallStates'], list):
                    tool_results = []
                    message['tool_call_states'] = item['toolCallStates']
                    for state in item['toolCallStates']:
                        if not isinstance(state, dict):
                            continue
                        if state.get('status') == 'done' and 'output' in state:
                            tr = {
                                'tool': (state.get('tool') or {}).get('function', {}).get('name'),
                                'output': state['output'],
                            }
                            if state.get('toolCallId'):
                                tr['tool_call_id'] = state['toolCallId']
                            tool_results.append(tr)
                        elif 'output' in state or 'error' in state:
                            tr = {
                                'tool': (state.get('tool') or {}).get('function', {}).get('name'),
                                'output': state.get('output', state.get('error')),
                                'status': state.get('status'),
                            }
                            if state.get('toolCallId'):
                                tr['tool_call_id'] = state['toolCallId']
                            tool_results.append(tr)
                    if tool_results:
                        message['tool_results'] = tool_results

                messages.append(message)

            if messages:
                conv = {
                    'messages': messages,
                    'source': 'continue',
                    'session_id': data.get('sessionId'),
                    'title': data.get('title'),
                    'workspace': data.get('workspaceDirectory'),
                }
                if data.get('dateCreated') is not None:
                    conv['created_at'] = data['dateCreated']
                for opt_k in ('mode', 'selectedProfileModel', 'contextItems', 'usage'):
                    if data.get(opt_k) is not None:
                        conv[opt_k] = data[opt_k]
                conversations.append(conv)

        except Exception as e:
            print(f"Error processing {session_file}: {e}")
            continue

    return conversations


def main():
    export_dir = parse_export_dir_arg('continue')
    print("=" * 80)
    print("CONTINUE AI ASSISTANT EXTRACTION")
    print("=" * 80)
    print()

    conversations = extract_continue_sessions()

    if not conversations:
        print("❌ No Continue sessions found!")
        return

    print(f"✅ Found {len(conversations)} conversations")

    total_messages = sum(len(c['messages']) for c in conversations)
    with_tools = sum(
        1 for c in conversations
        if any('tool_calls' in m or 'tool_results' in m for m in c['messages'])
    )
    with_reasoning = sum(
        1 for c in conversations
        if any('reasoning' in m for m in c['messages'])
    )

    print(f"Total messages: {total_messages}")
    print(f"With tool use: {with_tools}")
    print(f"With reasoning: {with_reasoning}")
    print()

    run_dir, chats_dir, written = write_chat_exports(
        conversations, 'continue', export_dir=export_dir
    )
    total_bytes = sum(cf.stat().st_size + mf.stat().st_size for _, cf, mf in written)
    print(f"✅ Saved {len(written)} chat(s) to: {chats_dir}")
    print(f"   Size: {total_bytes / 1024:.2f} KB")


if __name__ == '__main__':
    ensure_unicode_stdio()
    main()
