"""Extract Brave Search ``Ask`` shared conversations to JSON (+ Markdown).

Reverse-engineered from a Brave DevTools HAR capture of a shared
conversation (``~/Downloads/brave.har``). Opening a share loads the chat
with one TAP API call::

    GET https://search.brave.com/api/tap/v1/get_current_state
        ?id=<conversation_id>&symmetric_key=<key>&source=shared

``conversation_id`` is the ``conversation=`` query parameter of the page
URL (``https://search.brave.com/ask?q=...&conversation=<id>``). The
``symmetric_key`` is a per-share capability token carried by the share
link (query parameter, ``#<key>`` fragment, or ``--symmetric-key``); it
authorises the read, so it is never written to the export or logs.

The response is a two-element list ``[research_events, chat_events]``:

* ``chat_events`` -- the conversation stream: ``user`` turns interleaved
  with ``text_start`` / ``text_delta`` / ``text_stop`` fragments (the
  ``text_stop`` strings concatenate to the full assistant answer),
  ``augment_with_inline_citation`` sources, ``rag`` / ``tool_use`` /
  ``reasoning_progress`` / ``thinking_summary`` tool activity, and a
  trailing ``followups`` list per turn.
* ``research_events`` -- for deep-research turns, the sub-agent trace
  (``queries`` / ``analyzing`` / ``thinking`` / ``answer`` /
  ``blindspots`` / ``insights`` / ``progress`` ...). The raw trace is
  attached to the first assistant message as ``research_events``.

The ``run_tool`` calls seen in the HAR (``augment_with_web`` /
``augment_with_discussions`` replays with signed params) only re-fetch
search results for rendering; the saved state already contains the
answer, so they are not replayed here.

Usage::

    # Live, from a copied share URL (key in query or fragment):
    python extract_sharechat_brave.py "https://search.brave.com/ask?q=...&conversation=<id>#<key>"

    # Offline, from a DevTools HAR capture (no network):
    python extract_sharechat_brave.py --har ~/Downloads/brave.har

Live fetching is best-effort: Brave sits behind CloudFront and may answer
HTTP 403/429 to non-browser clients or once a captured key ages out. The
HAR path is the reliable one -- open the share in Brave, export the
DevTools network log as HAR, and pass it with ``--har``.

Output mirrors ``extract_sharechat_chatgpt.py``: one native-format chat
JSON (plus ``.metadata.json`` and a Markdown transcript).
"""

import argparse
import base64
import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import extraction_helpers

# Optional dependencies for browser-like TLS (Brave bot-walls plain urllib
# clients with HTTP 429). Mirrors extract_sharechat_chatgpt.py.
try:
    from curl_cffi import requests as cffi_requests

    HAS_CURL_CFFI = True
except ImportError:
    HAS_CURL_CFFI = False
    try:
        import requests as _requests
    except ImportError:  # pragma: no cover - stdlib urllib fallback below
        _requests = None  # type: ignore[assignment]

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

API_BASE = "https://search.brave.com/api/tap/v1/get_current_state"
PAGE_BASE = "https://search.brave.com/ask"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
)

_CONV_RE = re.compile(r"conversation=([A-Za-z0-9_-]+)")
_KEY_RE = re.compile(r"symmetric_key=([A-Za-z0-9_-]+)")
_BARE_ID_RE = re.compile(r"[0-9a-fA-F]{16,64}")
_FRAGMENT_KEY_RE = re.compile(r"[A-Za-z0-9_-]{20,}")


@dataclass
class ChatMessage:
    role: str
    content: str
    create_time: Optional[float]
    id: str


def parse_share_url(raw: str) -> Dict[str, Optional[str]]:
    """Split a Brave Ask share URL into conversation id + symmetric key.

    Accepts the ``/ask`` page URL (key in query or as the ``#fragment``),
    a pasted ``get_current_state`` API URL, or a bare conversation id.
    The returned ``url`` is the redacted page URL (no key/fragment).
    """
    text = (raw or "").strip()
    if _BARE_ID_RE.fullmatch(text):
        return {
            "conversation_id": text,
            "symmetric_key": None,
            "url": f"{PAGE_BASE}?conversation={text}",
            "query": None,
        }

    candidate = text if "://" in text else f"https://{text}"
    parsed = urllib.parse.urlparse(candidate)
    query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

    def first(*names: str) -> Optional[str]:
        for name in names:
            values = query.get(name)
            if values and values[0]:
                return values[0]
        return None

    conversation_id = first("conversation", "id", "share_id")
    if not conversation_id:
        match = _CONV_RE.search(text)
        conversation_id = match.group(1) if match else None

    symmetric_key = first("symmetric_key", "key")
    if not symmetric_key:
        match = _KEY_RE.search(text)
        symmetric_key = match.group(1) if match else None
    if not symmetric_key and parsed.fragment:
        frag_query = urllib.parse.parse_qs(parsed.fragment)
        for name in ("symmetric_key", "key"):
            if frag_query.get(name):
                symmetric_key = frag_query[name][0]
                break
        if not symmetric_key and _FRAGMENT_KEY_RE.fullmatch(parsed.fragment.strip()):
            # Links of the form ...&conversation=<id>#<symmetric_key>
            symmetric_key = parsed.fragment.strip()

    share_query = first("q")
    params: List[Tuple[str, str]] = []
    # HAR referers truncate long queries with a literal "..."; drop those.
    if share_query and not share_query.endswith("..."):
        params.append(("q", share_query))
    if conversation_id:
        params.append(("conversation", conversation_id))
    redacted = PAGE_BASE + (f"?{urllib.parse.urlencode(params)}" if params else "")
    if not parsed.netloc and not conversation_id:
        redacted = text.split("#", 1)[0]

    return {
        "conversation_id": conversation_id,
        "symmetric_key": symmetric_key,
        "url": redacted,
        "query": share_query,
    }


def _decode_har_content(content: Dict[str, Any]) -> str:
    text = content.get("text") or ""
    if content.get("encoding") == "base64" and text:
        try:
            return base64.b64decode(text).decode("utf-8", errors="replace")
        except Exception:
            return text
    return text


def _loads_state(text: str) -> Any:
    """Parse a state body; tolerate a base64 blob without an encoding flag."""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(base64.b64decode(text).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Could not parse Brave TAP state as JSON.") from exc


class BraveShareExtractor:
    """Extracts a Brave Ask shared conversation (TAP ``get_current_state``)."""

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        har_path: Optional[Any] = None,
        conversation_id: Optional[str] = None,
        symmetric_key: Optional[str] = None,
    ):
        parsed = parse_share_url(url) if url else {}
        self.url: str = parsed.get("url") or ""
        self.conversation_id: Optional[str] = conversation_id or parsed.get(
            "conversation_id"
        )
        self.symmetric_key: Optional[str] = symmetric_key or parsed.get(
            "symmetric_key"
        )
        self.har_path = Path(har_path) if har_path else None

    @property
    def share_id(self) -> str:
        return self.conversation_id or "unknown_share"

    # -- state acquisition -------------------------------------------------

    def fetch_state(self) -> Any:
        if self.har_path is not None:
            return self._state_from_har(self.har_path)
        if not self.conversation_id:
            raise ValueError(
                "No conversation id found. Pass a Brave Ask share URL "
                "containing conversation=<id>, a bare id, or --har."
            )
        return self._fetch_state_live()

    def _fetch_state_live(self) -> Any:
        params = [("id", self.conversation_id)]
        if self.symmetric_key:
            params.append(("symmetric_key", self.symmetric_key))
        else:
            logging.warning(
                "No symmetric_key supplied; the shared-state request may be "
                "rejected. Add the key from the share link (#<key> fragment "
                "or &symmetric_key=...) or pass --symmetric-key."
            )
        params.append(("source", "shared"))
        api_url = f"{API_BASE}?{urllib.parse.urlencode(params)}"
        logging.info(
            "Fetching Brave TAP state for conversation %s", self.conversation_id
        )
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Accept-Language": "en-US,en;q=0.9",
            "Origin": "https://search.brave.com",
            "Referer": self.url or PAGE_BASE,
        }
        body = self._http_get(api_url, headers)
        return _loads_state(body)

    @staticmethod
    def _http_error(status: int, body: str) -> ValueError:
        return ValueError(
            f"Brave TAP get_current_state failed with HTTP {status}: "
            f"{body[:300]} (Brave may bot-wall non-browser clients or expire "
            f"captured keys; re-capture the share in DevTools and use --har)"
        )

    @classmethod
    def _http_get(cls, api_url: str, headers: Dict[str, str]) -> str:
        if HAS_CURL_CFFI:
            response = cffi_requests.get(
                api_url, headers=headers, impersonate="chrome120", timeout=30
            )
            if response.status_code != 200:
                raise cls._http_error(response.status_code, response.text)
            return response.text
        if _requests is not None:
            response = _requests.get(api_url, headers=headers, timeout=30)
            if response.status_code != 200:
                raise cls._http_error(response.status_code, response.text)
            return response.text
        request = urllib.request.Request(api_url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise cls._http_error(exc.code, detail) from exc

    def _state_from_har(self, har_path: Path) -> Any:
        logging.info("Reading Brave TAP state from HAR %s", har_path)
        har = json.loads(
            extraction_helpers.read_text_lossless(har_path)
        )
        entries = har.get("log", {}).get("entries", []) if isinstance(har, dict) else []
        seen_urls: List[str] = []
        for entry in entries:
            request = entry.get("request", {}) or {}
            req_url = request.get("url", "") or ""
            seen_urls.append(req_url[:160])
            if "get_current_state" not in req_url:
                continue
            text = _decode_har_content(entry.get("response", {}).get("content", {}))
            if not text.strip():
                continue
            # Adopt id/key/page from the captured request when not given.
            info = parse_share_url(req_url)
            self.conversation_id = self.conversation_id or info["conversation_id"]
            self.symmetric_key = self.symmetric_key or info["symmetric_key"]
            headers = {
                h.get("name", "").lower(): h.get("value", "")
                for h in request.get("headers", [])
            }
            if headers.get("referer"):
                self.url = parse_share_url(headers["referer"])["url"] or self.url
            if not self.url and self.conversation_id:
                self.url = f"{PAGE_BASE}?conversation={self.conversation_id}"
            return _loads_state(text)
        raise ValueError(
            "No get_current_state response found in HAR. Entries seen: "
            + ("; ".join(seen_urls) if seen_urls else "<none>")
        )

    # -- state parsing -----------------------------------------------------

    @staticmethod
    def split_state(state: Any) -> Tuple[List[Any], List[Any]]:
        """Split a TAP state payload into ``(research_events, chat_events)``."""
        if isinstance(state, dict):
            for key in ("state", "data", "current_state", "result"):
                if key in state:
                    return BraveShareExtractor.split_state(state[key])
            lists = [v for v in state.values() if isinstance(v, list)]
            if lists:
                return BraveShareExtractor.split_state(lists)
            raise ValueError("Brave TAP state dict held no event lists.")
        if not isinstance(state, list):
            raise ValueError(f"Unexpected Brave TAP state type: {type(state).__name__}")

        dict_items = [x for x in state if isinstance(x, dict)]
        if dict_items and all("type" in x for x in dict_items) and len(dict_items) == len(state):
            return [], list(state)

        research: List[Any] = []
        chat: List[Any] = []
        for part in state:
            if not isinstance(part, list):
                continue
            if any(isinstance(i, dict) and "event" in i for i in part):
                research.extend(part)
            elif any(isinstance(i, dict) and "type" in i for i in part):
                chat = list(part)
            elif not chat:
                chat = list(part)
        return research, chat

    @staticmethod
    def parse_messages(
        chat_events: List[Any], research_events: Optional[List[Any]] = None
    ) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        """Reconstruct (title, messages, labels) from TAP chat events."""
        messages: List[Dict[str, Any]] = []
        labels: List[str] = []
        title = "Untitled Conversation"
        cur: Optional[Dict[str, Any]] = None

        def new_builder() -> Dict[str, Any]:
            return {
                "text_stop": [],
                "delta": [],
                "citations": [],
                "tools": [],
                "reasoning": [],
                "followups": [],
                "rag": [],
                "entities": [],
            }

        def flush() -> None:
            nonlocal cur
            if cur is None:
                return
            # text_stop fragments concatenate to the answer; text_delta is
            # the streaming fallback when a stop fragment is missing.
            text = "".join(cur["text_stop"]) or "".join(cur["delta"])
            text = text.strip()
            if text:
                msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": text,
                    "create_time": None,
                    "id": "",
                }
                for key in ("citations", "tools", "reasoning", "followups", "rag", "entities"):
                    label = {"tools": "tool_calls"}.get(key, key)
                    if cur[key]:
                        msg[label] = cur[key]
                messages.append(msg)
            cur = None

        for event in chat_events or []:
            if not isinstance(event, dict):
                continue
            etype = event.get("type")
            if etype == "user":
                flush()
                cur = new_builder()
                content = str(event.get("query") or "").strip()
                if content and title == "Untitled Conversation":
                    flat = " ".join(content.split())
                    title = flat if len(flat) <= 120 else flat[:117].rstrip() + "..."
                msg = {
                    "role": "user",
                    "content": content,
                    "create_time": None,
                    "id": "",
                }
                if event.get("quote"):
                    msg["quote"] = event["quote"]
                for flag in ("aborted", "is_edit", "is_from_ai_answer"):
                    if event.get(flag):
                        msg[flag] = True
                for key in ("thumbnails", "document_filenames"):
                    if event.get(key) is not None:
                        msg[key] = event[key]
                messages.append(msg)
                continue

            if cur is None:
                cur = new_builder()
            if etype == "text_stop":
                if isinstance(event.get("text"), str):
                    cur["text_stop"].append(event["text"])
            elif etype == "text_delta":
                if isinstance(event.get("delta"), str):
                    cur["delta"].append(event["delta"])
            elif etype == "augment_with_inline_citation":
                citation = {
                    k: event[k]
                    for k in ("url", "title", "snippet", "favicon")
                    if event.get(k) is not None
                }
                if citation.get("url"):
                    cur["citations"].append(citation)
            elif etype in ("augment_with_web", "augment_with_discussions"):
                tool_use = event.get("tool_use") if isinstance(event.get("tool_use"), dict) else {}
                # signed_params are replay credentials, not chat content.
                cur["tools"].append(
                    {
                        "name": etype,
                        "query": event.get("query"),
                        "arguments": tool_use.get("arguments"),
                    }
                )
            elif etype == "tool_use":
                cur["tools"].append(
                    {
                        "name": event.get("name"),
                        "id": event.get("id"),
                        "arguments": event.get("arguments"),
                    }
                )
            elif etype == "reasoning_progress":
                if event.get("text"):
                    cur["reasoning"].append(
                        {"type": "reasoning_progress", "text": event["text"]}
                    )
            elif etype == "thinking_summary":
                if event.get("summary"):
                    cur["reasoning"].append(
                        {"type": "thinking_summary", "text": event["summary"]}
                    )
            elif etype == "rag":
                cur["rag"].append(
                    {
                        "queries": event.get("queries"),
                        "urls": event.get("urls"),
                        "results": event.get("results"),
                    }
                )
            elif etype == "inline_entity":
                # sig/nonce signing material is not chat content.
                if event.get("name"):
                    cur["entities"].append(
                        {"name": event.get("name"), "about": event.get("about")}
                    )
            elif etype == "followups":
                if isinstance(event.get("followups"), list):
                    cur["followups"].extend(event["followups"])
            elif etype == "debug_labels":
                for label in event.get("labels") or []:
                    if label not in labels:
                        labels.append(label)
            # text_start and unknown event types carry no content.
        flush()

        if research_events:
            for msg in messages:
                if msg["role"] == "assistant":
                    msg["research_events"] = research_events
                    break
        return title, messages, labels

    def extract(self) -> Dict[str, Any]:
        state = self.fetch_state()
        research_events, chat_events = self.split_state(state)
        title, messages, labels = self.parse_messages(chat_events, research_events)
        result: Dict[str, Any] = {
            "title": title,
            "url": self.url,
            "message_count": len(messages),
            "messages": messages,
        }
        if labels:
            result["labels"] = labels
        return result


ROLE_HEADINGS = {
    "user": "🧑 User",
    "assistant": "🤖 Assistant",
    "tool": "🔧 Tool",
}


def conversation_to_markdown(conversation: Dict[str, Any]) -> str:
    """Renders a conversation record as readable Markdown."""
    title = conversation.get("title", "Untitled Conversation")
    lines = [
        f"# {title}",
        "",
        f"- Source: {conversation.get('url', '')}",
        f"- Session: `{conversation.get('session_id', '')}`",
        f"- Messages: {conversation.get('message_count', len(conversation.get('messages', [])))}",
        f"- Exported: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
    ]
    for i, msg in enumerate(conversation.get("messages", []), 1):
        role = msg.get("role", "unknown")
        heading = ROLE_HEADINGS.get(role, role.capitalize())
        lines.append(f"## {heading} ({i})")
        lines.append("")
        content = msg.get("content", "")
        lines.append(content if content.strip() else "_(empty)_")
        lines.append("")
        citations = msg.get("citations") or []
        if citations:
            lines.append("**Sources:**")
            lines.append("")
            seen_urls = set()
            for citation in citations:
                url = citation.get("url", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                label = citation.get("title") or url
                lines.append(f"- [{label}]({url})")
            lines.append("")
        meta = []
        if msg.get("id"):
            meta.append(f"id `{msg['id']}`")
        if msg.get("create_time"):
            try:
                ts = datetime.fromtimestamp(
                    float(msg["create_time"]), tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M UTC")
                meta.append(ts)
            except (ValueError, TypeError, OSError):
                pass
        if meta:
            lines.append(f"*{' · '.join(meta)}*")
            lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_markdown_file(path: Any, conversation: Dict[str, Any]) -> None:
    md_path = Path(str(path)).with_suffix(".md")
    md_path.write_text(conversation_to_markdown(conversation), encoding="utf-8")
    logging.info(f"Saved Markdown transcript to {md_path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract Brave Search Ask shared conversations to JSON."
    )
    parser.add_argument(
        "url",
        nargs="?",
        default=None,
        help=(
            "Brave Ask share URL (https://search.brave.com/ask?q=...&"
            "conversation=<id>, key via #<symmetric_key> fragment or "
            "&symmetric_key=...), a get_current_state API URL, or a bare "
            "conversation id"
        ),
    )
    parser.add_argument(
        "--har",
        default=None,
        help="HAR capture containing a get_current_state response (offline)",
    )
    parser.add_argument(
        "--symmetric-key",
        default=None,
        help="Per-share symmetric_key when the URL does not carry it",
    )
    parser.add_argument(
        "--conversation-id",
        default=None,
        help="Conversation id override (default: parsed from URL/HAR)",
    )
    parser.add_argument("-o", "--output", help="Output JSON file path", default=None)
    parser.add_argument(
        "--export_dir",
        "--export-dir",
        default=None,
        help="Export folder path (default: <cwd>/export/brave/)",
    )
    args = parser.parse_args(argv)

    if not args.url and not args.har:
        parser.error("a share URL (or bare conversation id) or --har is required")

    try:
        extractor = BraveShareExtractor(
            args.url,
            har_path=args.har,
            conversation_id=args.conversation_id,
            symmetric_key=args.symmetric_key,
        )
        result = extractor.extract()

        conversation: Dict[str, Any] = {
            "session_id": extractor.share_id,
            "source": "brave_ask_share",
            "url": result["url"],
            "title": result["title"],
            "message_count": result["message_count"],
            "messages": result["messages"],
        }
        if result.get("labels"):
            conversation["labels"] = result["labels"]

        export_dir = extraction_helpers.resolve_export_dir("brave", args.export_dir)
        if args.output:
            out_path = Path(args.output)
            if args.export_dir and not out_path.is_absolute() and out_path.parent == Path("."):
                out_path = export_dir / out_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            extraction_helpers.write_json_file(out_path, conversation)
            meta_out = out_path.with_suffix(".metadata.json")
            meta_payload = extraction_helpers.build_chat_metadata(
                conversation, extractor.share_id
            )
            extraction_helpers.write_json_file(meta_out, meta_payload)
            logging.info(
                f"Successfully saved {result['message_count']} messages to {out_path}"
            )
            write_markdown_file(out_path, conversation)
        else:
            run_dir, chats_dir, written = extraction_helpers.write_chat_exports(
                [conversation], "brave", export_dir=export_dir
            )
            chat_file = written[0][1]
            logging.info(
                f"Successfully saved conversation to {chat_file} "
                f"({result['message_count']} messages)"
            )
            md_path = chat_file.with_suffix(".md")
            write_markdown_file(md_path, conversation)

    except Exception as e:
        logging.error(f"Extraction failed: {e}")
        raise


if __name__ == "__main__":
    extraction_helpers.ensure_unicode_stdio()
    main()
