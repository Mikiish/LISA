"""Drive the stdio control plane using a separate, authenticated Codex CLI."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": "integer"}, "activation": {"type": "string"},
                   "worker": {"type": "string"}},
    "required": ["observation", "activation", "worker"], "additionalProperties": False,
}
INSTRUCTIONS = (
    "You are the scheduling policy for an event kernel. Choose one ready activation "
    "and one idle worker using only the supplied metadata. Consider critical dependencies "
    "and operand locality. Copy the observation number. Return only the decision JSON. "
    "Do not use tools. You do not need access to the data or filesystem.\n"
)


def choose(codex, model, directory, observation, rejection):
    """Only this observation, never runtime inputs or outputs, goes to Codex."""
    prompt = INSTRUCTIONS + json.dumps(observation, separators=(",", ":"))
    if rejection:
        prompt += "\nYour previous choice was rejected: " + rejection
    result = subprocess.run(
        [codex, "-a", "never", "exec", "--ephemeral", "--skip-git-repo-check",
         "-s", "read-only", "-m", model, "-c", 'model_reasoning_effort="low"',
         "-c", "features.shell_tool=false", "-c", "agents.enabled=false",
         "--output-schema", "decision.schema.json", "--json", "-"],
        input=prompt, text=True, capture_output=True, cwd=directory, timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"Codex failed ({result.returncode}): {result.stderr[-1200:]} "
                           f"{result.stdout[-600:]}")
    messages = []
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event.get("type") == "item.completed":
            item = event["item"]
            if item.get("type") == "agent_message":
                messages.append(item["text"])
            elif item.get("type") in {"command_execution", "mcp_tool_call", "collab_tool_call",
                                      "file_change", "web_search"}:
                raise RuntimeError("pilot used a tool instead of the metadata-only interface")
    if not messages:
        raise RuntimeError("Codex returned no decision")
    return json.loads(messages[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", default="codex", help="native Codex CLI, absolute path or on PATH")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--length", type=int, default=5)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    command = [sys.executable, "-B", "-m", "lisa", "run", "--policy", "stdio", "--length",
               str(args.length), "--results", str(args.results.resolve()),
               "--trace", str(args.trace.resolve())]
    with tempfile.TemporaryDirectory(prefix="lisa-pilot-") as directory:
        (Path(directory) / "decision.schema.json").write_text(json.dumps(SCHEMA), encoding="utf-8")
        # The coordinator owns both workers and the private output file.
        with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, bufsize=1) as kernel:
            count, attempts, rejection = 0, 0, None
            try:
                for line in kernel.stdout:
                    event = json.loads(line)
                    if event["type"] == "done":
                        print(json.dumps({**event, "model": args.model, "model_calls": count}))
                        return kernel.wait()
                    if event["type"] == "rejected":
                        attempts += 1
                        rejection = event["reason"]
                        if attempts >= 3:
                            raise RuntimeError("three rejected model decisions: " + rejection)
                        continue
                    if event["type"] != "observation":
                        raise RuntimeError("unexpected control message")
                    choice = choose(args.codex, args.model, directory, event, rejection)
                    count += 1
                    print(f"{count}: {choice}", file=sys.stderr, flush=True)
                    print(json.dumps(choice), file=kernel.stdin, flush=True)
                    if not rejection:
                        attempts = 0
                    rejection = None
                raise RuntimeError(f"kernel closed without a final status (exit {kernel.wait()})")
            finally:
                kernel.stdin.close()


if __name__ == "__main__":
    sys.exit(main())
