"""Model transports for the metadata-only scheduling pilot."""

import http.client
import json
import platform
import subprocess
import tempfile
from pathlib import Path


_OLLAMA_HOST = "127.0.0.1"
_OLLAMA_PORT = 11434
_CONNECT_TIMEOUT = 5
_RESPONSE_TIMEOUT = 180
_CODEX_TOOLS = {
    "command_execution", "mcp_tool_call", "collab_tool_call", "collab_agent_tool_call",
    "file_change", "web_search",
}


def _json_object(value, description):
    try:
        result = json.loads(value)
    except (ValueError, TypeError) as error:
        raise RuntimeError(f"{description} is not valid JSON: {error}") from error
    if not isinstance(result, dict):
        raise RuntimeError(f"{description} must be a JSON object")
    return result


def ask_codex(codex, model, directory, prompt, schema):
    """Run native Codex in read-only mode and return its last decision object."""
    directory = Path(directory).resolve()
    try:
        with tempfile.TemporaryDirectory(prefix="codex-schema-", dir=directory) as schema_dir:
            schema_path = Path(schema_dir) / "decision.schema.json"
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            result = subprocess.run(
                [codex, "-a", "never", "exec", "--ephemeral", "--skip-git-repo-check",
                 "-s", "read-only", "-m", model, "-c", 'model_reasoning_effort="low"',
                 "-c", "features.shell_tool=false", "-c", "agents.enabled=false",
                 "--output-schema", str(schema_path.relative_to(directory)), "--json", "-"],
                input=prompt, encoding="utf-8", capture_output=True, cwd=directory,
                timeout=_RESPONSE_TIMEOUT,
            )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Codex timed out waiting for a decision") from error
    except (OSError, UnicodeError) as error:
        raise RuntimeError(f"Codex could not run: {error}") from error
    if result.returncode:
        raise RuntimeError(f"Codex failed ({result.returncode}): {result.stderr[-1200:]} "
                           f"{result.stdout[-600:]}")

    message = None
    for line in result.stdout.splitlines():
        event = _json_object(line, "Codex event")
        if event.get("type") == "turn.failed":
            raise RuntimeError(f"Codex turn failed: {event.get('error')}")
        if event.get("type") != "item.completed":
            continue
        item = event.get("item")
        if not isinstance(item, dict):
            raise RuntimeError("Codex completed event has no item object")
        item_type = item.get("type")
        if item_type == "agent_message":
            message = item.get("text")
        elif isinstance(item_type, str) and item_type in _CODEX_TOOLS:
            raise RuntimeError("Codex pilot used a tool instead of the metadata-only interface")
    if not message:
        raise RuntimeError("Codex returned no decision")
    return _json_object(message, "Codex decision")


def _ollama_windows(path, body, timeout):
    """Reach a Windows-hosted server from WSL after a failed TCP connection."""
    url = f"http://{_OLLAMA_HOST}:{_OLLAMA_PORT}{path}"
    command = [
        "curl.exe", "--disable", "--noproxy", "*", "--silent", "--show-error",
        "--fail-with-body", "--connect-timeout", str(min(_CONNECT_TIMEOUT, timeout)),
        "--max-time", str(timeout),
    ]
    if body is not None:
        command.extend(["--header", "Content-Type: application/json", "--data-binary", "@-"])
    try:
        result = subprocess.run([*command, url], input=body, capture_output=True, timeout=timeout + 5)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Ollama Windows request timed out") from error
    except OSError as error:
        raise RuntimeError(f"Ollama Windows connection via curl.exe failed: {error}") from error
    if result.returncode:
        details = (result.stderr + result.stdout)[:1200].decode("utf-8", errors="replace")
        if result.returncode == 28:
            raise RuntimeError(f"Ollama Windows request timed out: {details}")
        raise RuntimeError(f"Ollama Windows request failed (curl {result.returncode}): {details}")
    return result.stdout


def _ollama_request(path, *, body=None, timeout=_RESPONSE_TIMEOUT):
    connection = http.client.HTTPConnection(
        _OLLAMA_HOST, _OLLAMA_PORT, timeout=min(_CONNECT_TIMEOUT, timeout),
    )
    try:
        try:
            connection.connect()
        except OSError as error:
            # A failed TCP connection guarantees no request has reached the native server.
            if "microsoft" in platform.release().lower():
                return _ollama_windows(path, body, timeout)
            raise RuntimeError(f"Ollama loopback connection failed: {error}") from error

        try:
            connection.sock.settimeout(timeout)
            if body is None:
                connection.request("GET", path)
            else:
                connection.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    details = response.read(1200).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Ollama HTTP {response.status}: {details}")
                return response.read()
        except TimeoutError as error:
            raise RuntimeError(f"Ollama timed out waiting for {path}") from error
        except (OSError, http.client.HTTPException) as error:
            raise RuntimeError(f"Ollama request failed: {error}") from error
    finally:
        connection.close()


def ollama_running_models():
    """Return the models loaded by the same local server used for decisions."""
    response = _json_object(_ollama_request("/api/ps", timeout=3), "Ollama model list")
    models = response.get("models")
    if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
        raise RuntimeError("Ollama returned an invalid list of running models")
    return models


def ask_ollama(model, prompt, schema, *, context_usage=None):
    """Return a structured decision from the local Ollama chat endpoint."""
    options = {"num_ctx": 4096}
    if context_usage is not None:
        options["num_predict"] = 512
        # ASCII JSON under a conservative byte ceiling leaves room for the chat template.
        if len(prompt.encode()) + len(json.dumps(schema).encode()) > 3000:
            raise ValueError("compact pilot prompt exceeds the context budget")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": "low" if model.startswith("gpt-oss:") else False,
        "stream": False,
        "format": schema,
        "options": options,
        "keep_alive": "5m",
    }).encode("utf-8")
    response = _json_object(_ollama_request("/api/chat", body=body), "Ollama response")
    if "error" in response:
        raise RuntimeError(f"Ollama inference failed: {response['error']}")
    if context_usage is not None:
        prompt_tokens = response["prompt_eval_count"]
        response_tokens = response["eval_count"]
        if prompt_tokens + 512 > 4096 or response.get("done_reason") == "length":
            raise RuntimeError("pilot exceeded its prompt or response token budget")
        context_usage.append((prompt_tokens, response_tokens))
    message = response.get("message")
    if not isinstance(message, dict) or not message.get("content"):
        raise RuntimeError("Ollama returned no decision")
    return _json_object(message["content"], "Ollama decision")
