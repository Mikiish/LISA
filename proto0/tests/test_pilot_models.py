"""Check the model pilot's public adapters without starting any models."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.codex_pilot import choose
from lisa.pilot_models import ask_codex, ask_ollama, ollama_running_models
from scripts.benchmark_resident import MODEL, warm_pilot


SCHEMA = {"type": "object", "properties": {"worker": {"type": "string"}}}
DECISION = {"worker": "worker-1"}
PROMPT = "Choisis selon les métadonnées."
WSL_KERNEL = "6.6.1-microsoft-standard-WSL2"


def _codex_item(kind, **fields):
    return json.dumps({"type": "item.completed", "item": {"type": kind, **fields}})


def _ollama_answer(content=json.dumps(DECISION)):
    return json.dumps({"message": {"content": content, "thinking": "Reasoning"}}).encode()


class CodexPilotTests(unittest.TestCase):
    def test_native_read_only_request_returns_last_decision(self):
        def codex(args, **kwargs):
            self.assertEqual(args[:4], ["codex", "-a", "never", "exec"])
            self.assertIn("--ephemeral", args)
            self.assertEqual(args[args.index("-s") + 1], "read-only")
            self.assertEqual(args[args.index("-m") + 1], "test-model")
            self.assertIn('model_reasoning_effort="low"', args)
            self.assertIn("features.shell_tool=false", args)
            self.assertIn("agents.enabled=false", args)
            self.assertEqual(args[-2:], ["--json", "-"])
            schema = kwargs["cwd"] / args[args.index("--output-schema") + 1]
            self.assertTrue(schema.is_relative_to(Path(directory)))
            self.assertEqual(json.loads(schema.read_text(encoding="utf-8")), SCHEMA)
            self.assertEqual(kwargs["input"], PROMPT)
            stdout = "\n".join([
                _codex_item("reasoning"),
                _codex_item("agent_message", text="working"),
                _codex_item("agent_message", text=json.dumps(DECISION)),
            ])
            return subprocess.CompletedProcess(args, 0, stdout, "")

        with TemporaryDirectory() as directory:
            with patch("lisa.pilot_models.subprocess.run", side_effect=codex) as run:
                self.assertEqual(ask_codex("codex", "test-model", directory, PROMPT, SCHEMA),
                                 DECISION)
            run.assert_called_once()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_codex_reports_subprocess_and_response_errors(self):
        cases = [
            (2, "", "authentication required", "Codex failed.*authentication required"),
            (0, "malformed output", "", "Codex event is not valid JSON"),
            (0, '{"type":"turn.failed","error":"request failed"}', "", "Codex turn failed"),
            (0, _codex_item("command_execution"), "", "Codex pilot used a tool"),
            (0, _codex_item("reasoning"), "", "Codex returned no decision"),
            (0, _codex_item("agent_message", text="[]"), "", "must be a JSON object"),
        ]
        with TemporaryDirectory() as directory:
            for code, stdout, stderr, message in cases:
                with self.subTest(message=message):
                    result = subprocess.CompletedProcess(["codex"], code, stdout, stderr)
                    with patch("lisa.pilot_models.subprocess.run", return_value=result):
                        with self.assertRaisesRegex(RuntimeError, message):
                            ask_codex("codex", "test-model", directory, PROMPT, SCHEMA)

    def test_codex_reports_timeout(self):
        with TemporaryDirectory() as directory:
            with patch("lisa.pilot_models.subprocess.run",
                       side_effect=subprocess.TimeoutExpired("codex", 180)):
                with self.assertRaisesRegex(RuntimeError, "Codex timed out"):
                    ask_codex("codex", "test-model", directory, PROMPT, SCHEMA)


class OllamaPilotTests(unittest.TestCase):
    def setUp(self):
        for target in ["http.client.HTTPConnection", "platform.release", "subprocess.run"]:
            patcher = patch(f"lisa.pilot_models.{target}")
            self.addCleanup(patcher.stop)
            setattr(self, target.rsplit(".", 1)[1], patcher.start())
        self.release.return_value = "6.8.0-generic"
        self.connection = self.HTTPConnection.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.read.return_value = _ollama_answer()

    def test_component_request_reserves_response_space(self):
        usage = []
        with self.assertRaisesRegex(ValueError, "context budget"):
            ask_ollama("test-model", "x" * 3000, SCHEMA, context_usage=usage)
        self.connection.request.assert_not_called()
        answer = {"message": {"content": json.dumps(DECISION)}, "done_reason":"stop",
                  "prompt_eval_count":300, "eval_count":43}
        self.response.read.return_value = json.dumps(answer).encode()
        self.assertEqual(ask_ollama("test-model", PROMPT, SCHEMA, context_usage=usage), DECISION)
        self.assertEqual(usage, [(300,43)])
        body = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual(body["options"], {"num_ctx":4096, "num_predict":512})
        self.response.read.return_value = json.dumps({**answer, "prompt_eval_count":3900}).encode()
        with self.assertRaisesRegex(RuntimeError, "token budget"):
            ask_ollama("test-model", PROMPT, SCHEMA, context_usage=usage)

    def test_posts_structured_request_on_native_loopback(self):
        self.assertEqual(ask_ollama("gpt-oss:20b", PROMPT, SCHEMA), DECISION)
        self.HTTPConnection.assert_called_once_with("127.0.0.1", 11434, timeout=5)
        self.connection.connect.assert_called_once_with()
        self.connection.request.assert_called_once()
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("POST", "/api/chat"))
        self.assertEqual(kwargs["headers"], {"Content-Type": "application/json"})
        self.assertEqual(json.loads(kwargs["body"]), {
            "model": "gpt-oss:20b",
            "messages": [{"role": "user", "content": PROMPT}],
            "format": SCHEMA,
            "think": "low",
            "stream": False,
            "keep_alive": "5m",
            "options": {"num_ctx": 4096},
        })
        self.run.assert_not_called()
        self.connection.close.assert_called_once_with()

    def test_tagged_ollama_models_stay_local_without_requiring_thinking(self):
        for model in ("qwen2.5:1.5b", "qwen3:4b"):
            with self.subTest(model=model):
                self.assertEqual(choose("codex", model, ".", {}, None), DECISION)
                body = json.loads(self.connection.request.call_args.kwargs["body"])
                self.assertEqual(body["model"], model)
                self.assertIs(body["think"], False)
        self.run.assert_not_called()

    def test_untagged_codex_model_uses_the_cli(self):
        with patch("examples.codex_pilot.ask_codex", return_value=DECISION) as ask:
            self.assertEqual(choose("codex", "gpt-6-luna", ".", {}, None), DECISION)
        ask.assert_called_once()
        self.connection.request.assert_not_called()

    def test_resident_warmup_checks_gpu_on_native_loopback_without_curl(self):
        model = {"name": MODEL, "digest": "abc", "size": 1024, "size_vram": 1024}
        self.response.read.side_effect = [
            _ollama_answer('{"ready":true}'), json.dumps({"models": [model]}).encode(),
        ]
        self.assertEqual(warm_pilot(), model)
        self.HTTPConnection.assert_called_with("127.0.0.1", 11434, timeout=3)
        self.connection.request.assert_called_with("GET", "/api/ps")
        self.assertEqual(self.connection.request.call_count, 2)
        self.run.assert_not_called()

    def test_warmup_rejects_partially_loaded_pilot(self):
        model = {"name": MODEL, "digest": "abc", "size": 1024, "size_vram": 512}
        self.response.read.side_effect = [
            _ollama_answer('{"ready":true}'), json.dumps({"models": [model]}).encode(),
        ]
        with self.assertRaisesRegex(RuntimeError, "complete pilot in GPU memory"):
            warm_pilot()

    def test_wsl_model_list_fallback_uses_get(self):
        self.release.return_value = WSL_KERNEL
        self.connection.connect.side_effect = ConnectionRefusedError("connection refused")
        self.run.return_value = subprocess.CompletedProcess(["curl.exe"], 0, b'{"models":[]}', b"")
        self.assertEqual(ollama_running_models(), [])
        command = self.run.call_args.args[0]
        self.assertEqual(command[-1], "http://127.0.0.1:11434/api/ps")
        self.assertNotIn("--data-binary", command)

    def test_wsl_retries_via_windows_only_after_failed_connect(self):
        self.release.return_value = WSL_KERNEL
        self.connection.connect.side_effect = ConnectionRefusedError("connection refused")
        self.run.return_value = subprocess.CompletedProcess(["curl.exe"], 0, _ollama_answer(), b"")
        self.assertEqual(ask_ollama("test-model", PROMPT, SCHEMA), DECISION)
        self.connection.request.assert_not_called()
        self.run.assert_called_once()
        args, kwargs = self.run.call_args
        self.assertEqual(args[0][0], "curl.exe")
        self.assertIn("--fail-with-body", args[0])
        self.assertEqual(args[0][-3:], ["--data-binary", "@-", "http://127.0.0.1:11434/api/chat"])
        self.assertEqual(json.loads(kwargs["input"])["messages"][0]["content"], PROMPT)

    def test_native_linux_connect_failure_reports_error(self):
        self.connection.connect.side_effect = ConnectionRefusedError("connection refused")
        with self.assertRaisesRegex(RuntimeError, "Ollama loopback connection failed"):
            ask_ollama("test-model", PROMPT, SCHEMA)
        self.connection.request.assert_not_called()
        self.run.assert_not_called()

    def test_wsl_server_timeout_does_not_repeat_inference(self):
        self.release.return_value = WSL_KERNEL
        self.connection.getresponse.side_effect = TimeoutError("read timed out")
        with self.assertRaisesRegex(RuntimeError, "Ollama timed out"):
            ask_ollama("test-model", PROMPT, SCHEMA)
        self.connection.request.assert_called_once()
        self.run.assert_not_called()

    def test_wsl_http_error_does_not_repeat_inference(self):
        self.release.return_value = WSL_KERNEL
        self.response.status = 500
        self.response.read.return_value = b'{"error":"runner stopped"}'
        with self.assertRaisesRegex(RuntimeError, "Ollama HTTP 500.*runner stopped"):
            ask_ollama("test-model", PROMPT, SCHEMA)
        self.connection.request.assert_called_once()
        self.run.assert_not_called()

    def test_model_errors_are_explicit_and_do_not_repeat_inference(self):
        cases = [
            (b'{"error":"runner stopped"}', "Ollama inference failed.*runner stopped"),
            (b'invalid', "Ollama response is not valid JSON"),
            (_ollama_answer(""), "Ollama returned no decision"),
            (_ollama_answer("bad output"), "Ollama decision is not valid JSON"),
            (_ollama_answer("[]"), "Ollama decision must be a JSON object"),
        ]
        for response, message in cases:
            with self.subTest(message=message):
                self.response.read.return_value = response
                with self.assertRaisesRegex(RuntimeError, message):
                    ask_ollama("test-model", PROMPT, SCHEMA)
        self.assertEqual(self.connection.request.call_count, len(cases))
        self.run.assert_not_called()

    def test_windows_curl_error_is_reported_without_retry(self):
        self.release.return_value = WSL_KERNEL
        self.connection.connect.side_effect = ConnectionRefusedError("connection refused")
        self.run.return_value = subprocess.CompletedProcess(
            ["curl.exe"], 22, b'{"error":"invalid model"}', b"HTTP 400\n",
        )
        with self.assertRaisesRegex(RuntimeError, "Ollama Windows request failed.*HTTP 400"):
            ask_ollama("test-model", PROMPT, SCHEMA)
        self.run.assert_called_once()
