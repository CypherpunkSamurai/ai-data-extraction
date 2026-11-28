import json
import tempfile
import unittest
from pathlib import Path

from extraction_helpers import (
    decode_bytes_lossless,
    read_text_lossless,
    write_conversations,
)


class NativeOutputTests(unittest.TestCase):
    def test_write_conversations_is_one_conversation_per_line(self):
        convs = [
            {"messages": [{"role": "user", "content": "你好"},
                          {"role": "assistant", "content": "ok"}],
             "source": "qwen", "session_id": "s1", "extra": {"n": 1}},
            {"messages": [{"role": "user", "content": "second"}],
             "source": "qwen", "session_id": "s2"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = write_conversations(convs, "qwen", base_dir=tmp)
            self.assertEqual(out.parent, Path(tmp))
            self.assertTrue(out.name.startswith("qwen_conversations_"))
            lines = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            first, second = (json.loads(line) for line in lines)
            self.assertEqual(first["messages"], convs[0]["messages"])
            self.assertEqual(first["extra"], {"n": 1})
            self.assertEqual(second["session_id"], "s2")
            self.assertNotIn("\\u4f60", lines[0])
            self.assertFalse((out.parent / "sessions").exists())
            self.assertFalse(list(out.parent.glob("*.meta.json")))

    def test_decode_bytes_lossless_policy(self):
        self.assertEqual(decode_bytes_lossless(b"\xef\xbb\xbfhello"), "hello")
        self.assertEqual(decode_bytes_lossless("你好".encode("utf-8")), "你好")
        self.assertEqual(decode_bytes_lossless(b"a\xffb"), "a\ufffdb")

    def test_read_text_lossless(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            path.write_bytes(b"\xef\xbb\xbf{\"a\": 1}")
            self.assertEqual(json.loads(read_text_lossless(path)), {"a": 1})


if __name__ == "__main__":
    unittest.main()
