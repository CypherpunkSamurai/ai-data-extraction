import base64
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import extract_sharechat_brave as brave

# Fake ids only -- never commit a real conversation id / symmetric_key.
CONV_ID = "0123456789abcdef0123456789abcdef01234567"
KEY = "test-symmetric-key-value-for-unit-tests-99"


def sample_state():
    research = [
        {"event": "queries", "queries": ["best stack"]},
        {"event": "answer", "final": True, "answer": "researched", "citations": []},
        {"event": "progress", "elasped_seconds": 1.5, "number_of_iterations": 1},
    ]
    chat = [
        {"type": "user", "query": "Best open-source deep research?", "quote": None,
         "aborted": False, "is_edit": False, "thumbnails": None,
         "document_filenames": None, "is_from_ai_answer": False},
        {"type": "debug_labels", "labels": ["category: deep_research"]},
        {"type": "text_start"},
        {"type": "text_delta", "delta": "First "},
        {"type": "text_stop", "text": "First "},
        {"type": "augment_with_inline_citation",
         "url": "https://example.com/a", "title": "A", "snippet": "s",
         "favicon": "https://example.com/f.ico"},
        {"type": "text_start"},
        {"type": "text_delta", "delta": "answer."},
        {"type": "text_stop", "text": "answer."},
        {"type": "augment_with_web", "query": "best stack", "service_response": None,
         "tool_use": {"type": "tool_use", "name": "augment_with_web",
                      "arguments": {"q": "best stack"},
                      "signed_params": {"sig": "secret", "nonce": "n"}}},
        {"type": "followups", "followups": ["Why that one?"]},
        {"type": "user", "query": "Follow-up question", "quote": None,
         "aborted": False, "is_edit": False, "thumbnails": None,
         "document_filenames": None, "is_from_ai_answer": False},
        {"type": "debug_labels", "labels": []},
        {"type": "reasoning_progress", "text": "Thinking about follow-up"},
        {"type": "text_start"},
        {"type": "text_delta", "delta": "\n\nSecond answer"},
        {"type": "text_stop", "text": "\n\nSecond answer"},
        {"type": "tool_use", "id": "chatcmpl-tool-1", "name": "web_search",
         "arguments": {"queries": ["x"], "context_budget": "medium"}},
        {"type": "followups", "followups": ["More?"]},
    ]
    return [research, chat]


class ParseShareUrlTests(unittest.TestCase):
    def test_query_key_and_redaction(self):
        info = brave.parse_share_url(
            f"https://search.brave.com/ask?q=hello+world&conversation={CONV_ID}"
            f"&symmetric_key={KEY}"
        )
        self.assertEqual(info["conversation_id"], CONV_ID)
        self.assertEqual(info["symmetric_key"], KEY)
        self.assertEqual(info["query"], "hello world")
        self.assertNotIn(KEY, info["url"])
        self.assertIn(CONV_ID, info["url"])

    def test_fragment_key(self):
        info = brave.parse_share_url(
            f"https://search.brave.com/ask?q=hi&conversation={CONV_ID}#{KEY}"
        )
        self.assertEqual(info["conversation_id"], CONV_ID)
        self.assertEqual(info["symmetric_key"], KEY)
        self.assertNotIn("#", info["url"])

    def test_api_url_and_bare_id(self):
        info = brave.parse_share_url(
            "https://search.brave.com/api/tap/v1/get_current_state"
            f"?id={CONV_ID}&symmetric_key={KEY}&source=shared"
        )
        self.assertEqual(info["conversation_id"], CONV_ID)
        self.assertEqual(info["symmetric_key"], KEY)

        bare = brave.parse_share_url(CONV_ID)
        self.assertEqual(bare["conversation_id"], CONV_ID)
        self.assertIsNone(bare["symmetric_key"])


class ParseStateTests(unittest.TestCase):
    def test_split_and_parse_messages(self):
        research, chat = brave.BraveShareExtractor.split_state(sample_state())
        self.assertEqual(len(research), 3)
        self.assertEqual(len(chat), 19)

        title, messages, labels = brave.BraveShareExtractor.parse_messages(
            chat, research
        )
        self.assertEqual(title, "Best open-source deep research?")
        self.assertEqual(labels, ["category: deep_research"])
        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "user", "assistant"])
        self.assertEqual(messages[0]["content"], "Best open-source deep research?")
        # text_stop fragments concatenate to the full answer, stripped.
        self.assertEqual(messages[1]["content"], "First answer.")
        self.assertEqual(messages[3]["content"], "Second answer")

        first = messages[1]
        self.assertEqual(first["citations"][0]["url"], "https://example.com/a")
        self.assertEqual(first["followups"], ["Why that one?"])
        # Deep-research trace rides on the first assistant message, and
        # signed_params signing material is stripped from tool calls.
        self.assertEqual(first["research_events"][-1]["event"], "progress")
        self.assertEqual(first["tool_calls"][0]["arguments"], {"q": "best stack"})
        self.assertNotIn("signed_params", json.dumps(first["tool_calls"]))

        second = messages[3]
        self.assertEqual(second["reasoning"][0]["text"],
                         "Thinking about follow-up")
        self.assertEqual(second["tool_calls"][0]["name"], "web_search")

    def test_delta_fallback_when_no_text_stop(self):
        chat = [
            {"type": "user", "query": "q"},
            {"type": "text_delta", "delta": "streamed"},
            {"type": "text_delta", "delta": " only"},
        ]
        _, messages, _ = brave.BraveShareExtractor.parse_messages(chat)
        self.assertEqual(messages[-1]["content"], "streamed only")


class HarTests(unittest.TestCase):
    def _write_har(self, directory):
        state = sample_state()
        encoded = base64.b64encode(
            json.dumps(state).encode("utf-8")
        ).decode("ascii")
        har = {
            "log": {
                "entries": [
                    {
                        "request": {
                            "method": "GET",
                            "url": (
                                "https://search.brave.com/api/tap/v1/"
                                f"get_current_state?id={CONV_ID}"
                                f"&symmetric_key={KEY}&source=shared"
                            ),
                            "headers": [
                                {"name": "referer",
                                 "value": "https://search.brave.com/ask"
                                          f"?q=Best+...&conversation={CONV_ID}"},
                            ],
                        },
                        "response": {
                            "status": 200,
                            "content": {
                                "mimeType": "application/json",
                                "text": encoded,
                                "encoding": "base64",
                            },
                        },
                    }
                ]
            }
        }
        path = Path(directory) / "brave.har"
        path.write_text(json.dumps(har), encoding="utf-8")
        return path

    def test_har_extraction_and_key_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            extractor = brave.BraveShareExtractor(har_path=self._write_har(tmp))
            result = extractor.extract()
            self.assertEqual(extractor.share_id, CONV_ID)
            self.assertEqual(result["message_count"], 4)
            self.assertEqual(result["url"],
                             f"https://search.brave.com/ask?conversation={CONV_ID}")
            self.assertNotIn(KEY, json.dumps(result))

    def test_cli_har_to_output_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            har = self._write_har(tmp)
            out = Path(tmp) / "brave.json"
            proc = subprocess.run(
                [sys.executable, "extract_sharechat_brave.py",
                 "--har", str(har), "-o", str(out)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn(KEY, proc.stdout + proc.stderr)
            conv = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(conv["source"], "brave_ask_share")
            self.assertEqual(conv["session_id"], CONV_ID)
            self.assertEqual(conv["message_count"], 4)
            self.assertTrue(out.with_suffix(".md").exists())
            self.assertTrue(out.with_suffix(".metadata.json").exists())
            md = out.with_suffix(".md").read_text(encoding="utf-8")
            self.assertIn("First answer.", md)
            self.assertIn("https://example.com/a", md)
            self.assertNotIn(KEY, md)


class MarkdownTests(unittest.TestCase):
    def test_markdown(self):
        conv = {
            "title": "T", "url": "https://search.brave.com/ask?conversation=x",
            "session_id": "x", "message_count": 2,
            "messages": [
                {"role": "user", "content": "hi", "id": "", "create_time": None},
                {"role": "assistant", "content": "hello", "id": "",
                 "create_time": None,
                 "citations": [{"url": "https://example.com", "title": "Ex"},
                               {"url": "https://example.com", "title": "Dup"}]},
            ],
        }
        md = brave.conversation_to_markdown(conv)
        self.assertIn("# T", md)
        self.assertIn("## 🤖 Assistant (2)", md)
        # Duplicate citation urls are listed once.
        self.assertEqual(md.count("https://example.com"), 1)


if __name__ == "__main__":
    unittest.main()
