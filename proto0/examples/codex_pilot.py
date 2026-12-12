"""Schedule GGML CPU workers with local Ollama or the Codex CLI."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from lisa.pilot_models import ask_codex, ask_ollama
from lisa.priority import PRIORITIES, dispatch_for, priorities_for, priority_snapshot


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

PRIORITY_SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": "integer"},
                   "priority": {"type": "string", "enum": list(PRIORITIES)}},
    "required": ["observation", "priority"], "additionalProperties": False,
}
PRIORITY_INSTRUCTIONS = (
    "Choose a scheduling priority for the next {horizon} accepted activations. "
    "Consider dependencies and inter-worker FP32 transfers. locality minimizes incoming "
    "cross-worker bytes, then token index. oldest minimizes token index, then bytes. "
    "keys first favors q/k/prefix_k/scores/weights; values first favors v/prefix_v/output. "
    "Within a branch prefer smaller token indices, then fewer transferred bytes. "
    "Use only the supplied metadata. Copy the observation number. Return only the priority JSON.\n"
)


def request(codex, model, directory, observation, rejection, instructions, schema, *, context_usage=None):
    prompt = instructions + json.dumps(observation, separators=(",", ":"))
    if rejection:
        prompt += "\nYour previous choice was rejected: " + rejection
    # Tagged models (name:tag) belong to the local Ollama service.
    if ":" in model:
        return ask_ollama(model, prompt, schema, context_usage=context_usage)
    return ask_codex(codex, model, directory, prompt, schema)


def choose(codex, model, directory, observation, rejection):
    return request(codex, model, directory, observation, rejection, INSTRUCTIONS, SCHEMA)


def component_priority(codex, model, directory, event, rejection, horizon, context_usage):
    options = priorities_for(event)
    schema = {**PRIORITY_SCHEMA, "properties": {
        "observation": {"type": "integer"}, "priority": {"type": "string", "enum": list(options)}}}
    snapshot = {**priority_snapshot(event), "priorities": options}
    instructions = (
        f"Choose a priority for {horizon} accepted dispatches. "
        "Minimize inter-worker FP32 transfers while advancing the earliest token. "
        "locality minimizes remote bytes, oldest prioritizes the smallest token index. "
        "focus:<instance> prefers its ready jobs, then oldest and locality. "
        "Groups report ready jobs, earliest token, and minimum remote bytes per idle worker. "
        "Return the observation number and one listed priority as JSON.\n"
    )
    return request(codex, model, directory, snapshot, rejection, instructions, schema,
                   context_usage=context_usage)


def drive(source, sink, consult, horizon):
    calls = refusals = consecutive = remaining = 0
    priority = pending = rejection = None
    for line in source:
        event = json.loads(line)
        if event["type"] == "rejected":
            rejection = event["reason"]
            pending = priority = None
            remaining = 0
            consecutive += 1
            refusals += 1
            if consecutive >= 3:
                raise RuntimeError(f"three consecutive rejections: {rejection}")
            continue

        # A new observation (or done) acknowledges the previous dispatch.
        if pending is not None:
            if priority is not None:
                remaining -= 1
            pending = rejection = None
            consecutive = 0
        if event["type"] == "done":
            return {**event, "model_calls": calls, "rejections": refusals}
        if event["type"] != "observation":
            raise RuntimeError(f"unexpected control message: {event['type']}")

        if remaining == 0:
            while True:
                calls += 1
                reply = consult(event, rejection)
                print(json.dumps({"call": calls, "reply": reply}), file=sys.stderr, flush=True)
                if horizon == 1:
                    choice = reply  # The kernel validates direct model decisions.
                    break
                if (isinstance(reply, dict) and set(reply) == {"observation", "priority"}
                        and type(reply["observation"]) is int
                        and reply["observation"] == event["observation"]
                        and reply["priority"] in priorities_for(event)):
                    priority, remaining = reply["priority"], horizon
                    break
                rejection = "expected a supported priority for the current observation"
                consecutive += 1
                refusals += 1
                if consecutive >= 3:
                    raise RuntimeError(f"three consecutive rejections: {rejection}")
        if priority is not None:
            choice = dispatch_for(priority, event)
        print(json.dumps(choice), file=sink, flush=True)
        pending = True
    raise RuntimeError("kernel closed without a final status")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", default="codex", help="Codex CLI for hosted pilots")
    parser.add_argument("--model", default="gpt-oss:20b",
                        help="name:tag via local Ollama (default gpt-oss:20b), or e.g. gpt-6-luna via Codex")
    parser.add_argument("--horizon", type=int, default=1,
                        help="accepted dispatches per priority; 1 requests individual decisions")
    parser.add_argument("--program", type=Path, help="DSL program passed to the coordinator")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--length", type=int, default=5)
    inputs.add_argument("--fixture", type=Path, help="private fixture read only by the coordinator")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be at least one")
    command = [sys.executable, "-B", "-m", "lisa", "run", "--policy", "stdio",
               "--results", str(args.results.resolve()),
               "--trace", str(args.trace.resolve())]
    command += ["--fixture", str(args.fixture.resolve())] if args.fixture else ["--length", str(args.length)]
    if args.program:
        command += ["--program", str(args.program.resolve())]
    context_usage = []
    with tempfile.TemporaryDirectory(prefix="lisa-pilot-") as directory:
        def consult(event, rejection):
            if args.horizon == 1:
                return choose(args.codex, args.model, directory, event, rejection)
            if "focus_instances" in event:
                return component_priority(args.codex, args.model, directory, event, rejection,
                                          args.horizon, context_usage)
            instructions = PRIORITY_INSTRUCTIONS.format(horizon=args.horizon)
            return request(args.codex, args.model, directory, event, rejection,
                           instructions, PRIORITY_SCHEMA)

        start = time.monotonic()
        with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, bufsize=1) as kernel:
            try:
                summary = drive(kernel.stdout, kernel.stdin, consult, args.horizon)
            finally:
                kernel.stdin.close()
            status = kernel.wait()
        if status == 0:
            if context_usage:
                summary.update(max_prompt_tokens=max(p for p, _ in context_usage),
                               max_response_tokens=max(r for _, r in context_usage),
                               response_reserve=512, num_ctx=4096)
            print(json.dumps({**summary, "model": args.model, "horizon": args.horizon,
                              "elapsed_s": time.monotonic() - start}))
        return status


if __name__ == "__main__":
    sys.exit(main())
