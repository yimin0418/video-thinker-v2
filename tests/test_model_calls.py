"""Exercise the request boundary without a GPU or a running model server."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime.models.model_calls import Backend, ModelCalls, parse_response


class ModelCallTests(unittest.TestCase):
    def test_response_boundaries(self):
        self.assertEqual(parse_response('```json\n{"answer":"A"}\n```'), {"answer": "A"})
        for raw in ('{"answer":"A"} {"answer":"B"}', '[]', 'possibly {"answer":"B"}'):
            with self.assertRaises(ValueError):
                parse_response(raw)

    @patch("runtime.models.model_calls.os.environ", {})
    @patch("runtime.models.vlm_client.urllib.request.urlopen")
    def test_http_openai_request(self, urlopen):
        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": '{"answer":2}'}}]}).encode()
        backend = Backend({"backend": "http", "base_url": "http://127.0.0.1:8000/v1", "model": "fixture"})
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / "private_time_15.jpg"
            frame.write_bytes(b"test_image")
            result = backend.generate("test question", [frame], dict(seed=3, temperature=0, max_tokens=128))
        self.assertEqual(parse_response(result), {"answer": 2})
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        payload = json.loads(req.data)
        self.assertEqual(payload["seed"], 3)
        self.assertNotIn("private", str(payload))
        content = payload["messages"][0]["content"]
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(content[1]["text"], "test question")

    @patch("runtime.models.model_calls.os.environ", {"DEEPSEEK_API_KEY": "fake-flash", "VT2_API_KEY": "fake-vt2"})
    @patch("urllib.request.urlopen", side_effect=AssertionError("Flash must use the no-redirect opener"))
    @patch("urllib.request.build_opener")
    def test_flash_request_and_recorded_usage(self, build_opener, urlopen):
        usage = dict(prompt_tokens=10, completion_tokens=3, total_tokens=13,
                     prompt_cache_hit_tokens=6, prompt_cache_miss_tokens=4)
        send = build_opener.return_value.open
        send.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": '{"answer":"A"}'}}],
            "usage": {**usage, "unrelated": 99},
        }).encode()
        for base in ("https://api.deepseek.com", "https://api.deepseek.com/v1/"):
            with self.subTest(base=base), tempfile.TemporaryDirectory() as tmp:
                config = dict(backend="http", model="deepseek-flash", base_url=base,
                              seed=7, retries=0, audit_temperature=0.2)
                calls = ModelCalls(Path(tmp), Backend(config), config, replay=False)
                self.assertEqual(calls("audit_1", "Q", [], self.assertTrue), {"answer": "A"})
                req = send.call_args.args[0]
                self.assertEqual(req.full_url, base.rstrip("/") + "/chat/completions")
                self.assertEqual(req.get_header("Authorization"), "Bearer fake-flash")
                payload = json.loads(req.data)
                self.assertEqual(payload["thinking"], {"type": "disabled"})
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                self.assertEqual(payload["max_tokens"], 128)
                record = next(Path(tmp).glob("*.json")).read_text()
                self.assertEqual(json.loads(record)["attempts"][0]["usage"], usage)
                self.assertNotIn("fake-flash", record)

    @patch("runtime.models.model_calls.os.environ", {"DEEPSEEK_API_KEY": "fake-flash"})
    @patch("urllib.request.build_opener", side_effect=AssertionError("unexpected Flash mode"))
    @patch("urllib.request.urlopen")
    def test_unofficial_urls_do_not_get_flash_credentials(self, urlopen, build_opener):
        urlopen.return_value.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"{}"}}]}'
        for base in ("https://api.deepseek.com.example/v1", "http://api.deepseek.com/v1"):
            with self.subTest(base=base):
                Backend(dict(backend="http", model="deepseek-flash", base_url=base)).generate("Q", [], {})
                req = urlopen.call_args.args[0]
                self.assertEqual(req.get_header("Authorization"), "Bearer EMPTY")
                payload = json.loads(req.data)
                self.assertNotIn("thinking", payload)
                self.assertNotIn("response_format", payload)

    @patch("runtime.models.model_calls.os.environ", {})
    @patch("runtime.models.model_calls.OpenAICompatVLMClient")
    def test_flash_requires_credentials_before_connecting(self, client):
        backend = Backend(dict(backend="http", model="deepseek-flash", base_url="https://api.deepseek.com"))
        with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
            backend.generate("Q", [], {})
        client.assert_not_called()

    @patch("runtime.models.model_calls.LocalVllmRunner")
    def test_local_model_is_lazy_and_shared(self, cls):
        engine = Backend({"backend": "vllm", "model": "/opt/ml/input/data/model", "tp": 2})
        cls.assert_not_called()
        cls.return_value.chat_batch.return_value = ['{"answer":"B"}']
        sampling = dict(seed=7, temperature=0.4, max_tokens=128)
        for _ in range(2):
            self.assertEqual(engine.generate("Q", [Path("sample.jpg")], sampling), '{"answer":"B"}')
        cls.assert_called_once_with("/opt/ml/input/data/model", tp=2)
        args, kwargs = cls.return_value.chat_batch.call_args
        self.assertEqual(sampling, kwargs)
        self.assertTrue(args[0][0][0]["content"][0]["image_url"]["url"].startswith("file://"))
