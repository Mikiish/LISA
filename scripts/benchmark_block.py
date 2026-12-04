"""Run or re-audit the 5-token CPU block experiment. Run in WSL from any directory."""

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.codex_pilot import component_priority
from lisa.__main__ import verify_component
from lisa.driver import replay
from lisa.fixture import load_fixture
from lisa.language import parse
from lisa.metrics import Traffic
from lisa.pilot_models import ask_ollama
from lisa.priority import dispatch_for, priorities_for, priority_snapshot, remote_bytes

PROGRAM = ROOT / "examples/block.lisa"
FIXTURE = ROOT / "examples/block-five.json"
MODEL = "gpt-oss:20b"
CASES = [("locality", 0), ("oldest", 0)] + [
    (f"round{n}-h{h}", h) for n, order in enumerate(itertools.permutations((4, 8, 16)), 1) for h in order
]


def audit(directory, name, horizon, evidence):
    source, program, fixture, fingerprints = evidence
    def load(suffix):
        return json.loads((directory / f"{name}.{suffix}.json").read_text())

    summary, trace, results = load("summary"), load("trace"), load("outputs")
    numerical = verify_component(results, program, fixture, fingerprints, "block")
    for artifact in (trace, summary):
        if any(artifact.get(k) != v for k, v in fingerprints.items()):
            raise ValueError(f"{name}: mismatched artifact fingerprints")
    calls = [json.loads(line) for line in (directory / f"{name}.calls.jsonl").read_text().splitlines()]
    index = dispatches = peak_ready = renewals_changed_choice = peak_snapshot_bytes = 0
    active = None
    by_instance = Counter()
    mlp_paths = {".".join(r.instance_path) for r in program.rules if r.component == "GatedMLP"}
    mlp_renewals = Counter()
    def inspect(state, event):
        nonlocal index, dispatches, active, peak_ready, renewals_changed_choice, peak_snapshot_bytes
        peak_ready = max(peak_ready, len(state["ready"]))
        peak_snapshot_bytes = max(peak_snapshot_bytes, len(json.dumps(priority_snapshot(state)).encode()))
        if horizon and dispatches % horizon == 0:
            previous = active
            while True:
                record = calls[index]
                index += 1
                reply = record["reply"]
                if record["call"] != index:
                    raise ValueError("model call sequence mismatch")
                if (isinstance(reply, dict) and set(reply) == {"priority", "observation"}
                        and type(reply["observation"]) is int and reply["observation"] == state["observation"]
                        and reply["priority"] in priorities_for(state)):
                    active = reply["priority"]
                    break
            if previous:
                before, after = dispatch_for(previous, state), dispatch_for(active, state)
                renewals_changed_choice += before != after
                if any(job["instance"] in mlp_paths for job in state["ready"]):
                    mlp_renewals["consulted"] += 1
                    mlp_renewals["changed"] += before != after
                    jobs = {job["activation"]: job for job in state["ready"]}
                    mlp_renewals["next_bytes_delta"] += (
                        remote_bytes(jobs[after["activation"]], after["worker"])
                        - remote_bytes(jobs[before["activation"]], before["worker"]))
        action = dispatch_for(active if horizon else name, state)
        if {"event":"dispatch", **action} != event:
            raise ValueError(f"{name}: decision differs at dispatch {dispatches + 1}")
        job = next(item for item in state["ready"] if item["activation"] == action["activation"])
        by_instance[job["instance"]] += remote_bytes(job, action["worker"])
        dispatches += 1

    traffic = Traffic()
    runs = replay(program, source.encode(), trace, traffic, inspect)
    if (runs != {"demo":{"end":5, "frontier":5, "status":"done"}} or dispatches != 135
            or index != len(calls) or index != summary.get("model_calls", 0)
            or traffic.report() != summary["traffic"] or sum(by_instance.values()) != traffic.cross_worker_bytes):
        raise ValueError(f"{name}: replay differs from execution")
    if horizon:
        expected = (dispatches + horizon - 1) // horizon
        if (summary["model"] != MODEL or summary["horizon"] != horizon
                or index != expected + summary["rejections"] or summary["num_ctx"] != 4096
                or summary["max_prompt_tokens"] + summary["response_reserve"] > 4096):
            raise ValueError(f"{name}: incorrect model accounting")
    return {"case": name, "horizon": horizon, "calls": index, "rejections":summary.get("rejections", 0),
            "seconds":summary["elapsed_s"], "w0":traffic.placements["w0"], "w1":traffic.placements["w1"],
            "cross_operands":traffic.cross_worker_operands, "cross_bytes":traffic.cross_worker_bytes,
            "pipe_sent":traffic.sent_bytes, "pipe_received":traffic.received_bytes, "peak_ready":peak_ready,
            "peak_snapshot_bytes":peak_snapshot_bytes, "max_prompt_tokens":summary.get("max_prompt_tokens", 0),
            "max_response_tokens":summary.get("max_response_tokens", 0),
            "renewals_changing_next_pair":renewals_changed_choice, "cross_bytes_by_instance":dict(by_instance),
            "renewals_with_mlp_ready":mlp_renewals["consulted"], "changed_with_mlp_ready":mlp_renewals["changed"],
            "immediate_bytes_delta_with_mlp_ready":mlp_renewals["next_bytes_delta"],
            "max_abs_error":numerical["max_abs_error"],
            "outputs_sha256":hashlib.sha256(json.dumps(results["outputs"], sort_keys=True).encode()).hexdigest()}


def run_case(directory, name, horizon):
    command = [sys.executable, "-B"]
    if horizon:
        command += ["examples/codex_pilot.py", "--model", MODEL, "--horizon", str(horizon)]
    else:
        command += ["-m", "lisa", "run", "--policy", name]
    command += ["--program", str(PROGRAM), "--fixture", str(FIXTURE),
                "--trace", str(directory / f"{name}.trace.json"), "--results", str(directory / f"{name}.outputs.json")]
    start = time.monotonic()
    with (directory / f"{name}.calls.jsonl").open("w") as log:
        proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, text=True)
    if proc.returncode:
        raise RuntimeError(f"{name} failed: see {directory / (name + '.calls.jsonl')}")
    summary = json.loads(proc.stdout)
    summary.setdefault("elapsed_s", time.monotonic() - start)
    (directory / f"{name}.summary.json").write_text(json.dumps(summary) + "\n")


def check_peak_context(directory, rows, program, source, audit_only):
    # Measure the actual template/tokenizer even if no renewal fell on the widest frontier.
    peak = max(rows, key=lambda row: row["peak_ready"])
    trace = json.loads((directory / (peak["case"] + ".trace.json")).read_text())
    state = None
    def capture(observation, event):
        nonlocal state
        if state is None and len(observation["ready"]) == peak["peak_ready"]:
            state = observation
    replay(program, source.encode(), trace, inspect_dispatch=capture)
    snapshot = priority_snapshot(state)
    path = directory / "peak-context.json"
    if not path.exists() and not audit_only:
        usage = []
        choice = component_priority(None, MODEL, None, state, None, 4, usage)
        prompt_tokens, response_tokens = usage[0]
        path.write_text(json.dumps({"case":peak["case"], "snapshot":snapshot, "ready":peak["peak_ready"],
                                    "reply":choice, "prompt_tokens":prompt_tokens, "response_tokens":response_tokens,
                                    "model":MODEL, "response_reserve":512, "num_ctx":4096}, indent=2) + "\n")
    probe = json.loads(path.read_text())
    if (probe["case"] != peak["case"] or probe["snapshot"] != snapshot or probe["ready"] != len(state["ready"])
            or probe["model"] != MODEL or probe["response_reserve"] != 512 or probe["num_ctx"] != 4096
            or not 0 < probe["prompt_tokens"] <= 4096 - 512 or not 0 < probe["response_tokens"] <= 512):
        raise ValueError("invalid peak concurrency context measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory for traces, consultations and report")
    parser.add_argument("--audit-only", action="store_true", help="recheck existing evidence without running models")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not args.audit_only:
        directory.mkdir(parents=True, exist_ok=True)
    source = PROGRAM.read_text(encoding="utf-8")
    program = parse(source, str(PROGRAM))
    fixture = load_fixture(FIXTURE, program)
    fingerprints = {"program_sha256":hashlib.sha256(source.encode()).hexdigest(), "fixture_sha256":fixture.digest()}
    rows = []
    warm = False
    for name, horizon in CASES:
        if not (directory / f"{name}.summary.json").exists() and not args.audit_only:
            if horizon and not warm:
                schema = {"type":"object", "properties":{"ready":{"type":"boolean"}}, "required":["ready"]}
                ask_ollama(MODEL, 'Return {"ready":true}.', schema)
                warm = True
            run_case(directory, name, horizon)
        row = audit(directory, name, horizon, (source, program, fixture, fingerprints))
        rows.append(row)
        if row["outputs_sha256"] != rows[0]["outputs_sha256"]:
            raise ValueError(f"{name}: numerical output differs between schedules")
        print(f"{name}: {row['calls']} calls, {row['cross_bytes']} cross-worker bytes, {row['seconds']:.2f}s", flush=True)
    check_peak_context(directory, rows, program, source, args.audit_only)
    with (directory / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for horizon in (4, 8, 16):
        group = [r for r in rows if r["horizon"] == horizon]
        summary[horizon] = {
            "median_seconds": statistics.median(r["seconds"] for r in group),
            **{key: [r[key] for r in group] for key in ("calls","rejections","cross_operands","cross_bytes",
                                                        "w0","w1","renewals_changing_next_pair")},
            "peak_prompt_tokens":max(r["max_prompt_tokens"] for r in group),
            "peak_response_tokens":max(r["max_response_tokens"] for r in group)}
    (directory / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
