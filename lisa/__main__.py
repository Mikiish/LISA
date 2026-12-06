"""Command-line entry point for the LISA prototype."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import sys
from pathlib import Path

from .driver import Execution, StdioPilot, replay
from .fixture import demo, four_streams, load_fixture
from .language import parse
from .metrics import Traffic
from .workers import WorkerError, WorkerPool


ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "attention.lisa"
FOUR_HEAD = ROOT / "examples" / "block-four.lisa"
FOUR_FIXTURE = ROOT / "examples" / "block-four-five.json"


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resident_stats(resident):
    """Sum only completed pipe exchanges, including initialization and release."""
    jobs = resident["activations"]
    legs = [leg for job in jobs for leg in job["legs"]] + resident["control_legs"]
    wire = {
        direction: {field: sum(leg[side][field] for leg in legs)
                    for field in ("header_bytes", "tensor_bytes", "kv_bytes", "total_bytes")}
        for direction, side in (("host_to_worker", "request"), ("worker_to_host", "response"))
    }
    return {"activations": len(jobs), "pipe_exchanges": len(legs), "wire": wire}


def arguments():
    from .resident import POLICIES

    parser = argparse.ArgumentParser(prog="python3 -m lisa")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="check the DSL and its shape and causality rules")
    validate.add_argument("program", type=Path, nargs="?", default=EXAMPLE)
    inspect = sub.add_parser("inspect", help="print the expanded graph and source provenance")
    inspect.add_argument("program", type=Path)
    run = sub.add_parser("run", help="start two persistent GGML CPU workers")
    run.add_argument("--program", type=Path, default=EXAMPLE)
    run.add_argument("--worker", type=Path, default=ROOT / "build" / "lisa-worker")
    run.add_argument("--window", type=int, default=2)
    inputs = run.add_mutually_exclusive_group()
    inputs.add_argument("--fixture", type=Path, help="private inputs and weights as JSON")
    inputs.add_argument("--length", type=nonnegative, default=5, help="number of demo tokens")
    run.add_argument("--policy", choices=("deterministic", "keys-first", "values-first", "locality", "oldest", "stdio"),
                     default="deterministic")
    run.add_argument("--trace", type=Path, help="write the ordered logical journal")
    run.add_argument("--results", type=Path, help="write numerical outputs on the data plane")
    resident = sub.add_parser("resident", help="run a block with per-head KV storage on two CPU workers")
    resident.add_argument("--program", type=Path, default=FOUR_HEAD)
    resident.add_argument("--fixture", type=Path, default=FOUR_FIXTURE)
    resident.add_argument("--worker", type=Path, default=ROOT / "build" / "lisa-worker")
    resident.add_argument("--window", type=int, default=2)
    resident.add_argument("--policy", choices=POLICIES, default="split")
    resident.add_argument("--mirrored", action="store_true", help="swap the two cache owners")
    resident.add_argument("--four-streams", action="store_true", help="run four rotations of the fixture together")
    resident.add_argument("--trace", type=Path, help="write logical events and observed pipe traffic")
    resident.add_argument("--results", type=Path, help="write numerical outputs for independent verification")
    play = sub.add_parser("replay", help="verify the logical event order without loading tensors")
    play.add_argument("trace", type=Path)
    play.add_argument("--program", type=Path, default=EXAMPLE)
    play.add_argument("--stats", action="store_true", help="recompute placements and FP32 traffic")
    verify = sub.add_parser("verify-demo", help="compare a demo result file with full causal attention")
    verify.add_argument("results", type=Path)
    verify.add_argument("--length", type=nonnegative, default=5)
    check = sub.add_parser("verify", help="verify a component result against its independent oracle")
    check.add_argument("results", type=Path)
    check.add_argument("--program", type=Path, required=True)
    check_inputs = check.add_mutually_exclusive_group()
    check_inputs.add_argument("--fixture", type=Path, help="same input file as the run")
    check_inputs.add_argument("--length", type=nonnegative, default=5, help="length of generated demo data")
    check.add_argument("--oracle", choices=("block", "head"), default="block")
    check.add_argument("--four-streams", action="store_true", help="verify the four rotated input streams")
    return parser.parse_args()


def verify_demo(path, length):
    from .oracle import attention

    program = parse(EXAMPLE.read_text(encoding="utf-8"), str(EXAMPLE))
    expected = attention(demo(program, length), "demo")
    supplied = read_json(path)
    rows = supplied["demo"]["output"]
    largest = check_vectors(rows, expected)
    return {"verified_tokens": length, "max_abs_error": largest, "atol": 1e-5, "rtol": 1e-4}


def check_vectors(rows, expected):
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("unexpected number of output tokens")
    largest = 0.0
    for t, (got, want) in enumerate(zip(rows, expected)):
        if not isinstance(got, list) or len(got) != len(want):
            raise ValueError(f"wrong output shape at token {t}")
        for value, reference in zip(got, want):
            if type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max:
                raise ValueError(f"invalid value at token {t}")
            error = abs(value - reference)
            if error > 1e-5 + 1e-4 * abs(reference):
                raise ValueError(f"oracle mismatch at token {t}")
            largest = max(largest, error)
    return largest


def verify_component(results, program, fixture, fingerprints, oracle):
    from .oracle import attention, block

    if not isinstance(results, dict) or results.get("version") != 2 or any(
        results.get(k) != v for k, v in fingerprints.items()
    ):
        raise ValueError("result version, program or fixture fingerprint mismatch")
    outputs = results["outputs"]
    if not isinstance(outputs, dict) or outputs.keys() != fixture.streams.keys() or len(program.outputs) != 1:
        raise ValueError("unexpected runs or output ports for the reference model")
    port, = program.outputs
    largest = 0.0
    for run in fixture.streams:
        if not isinstance(outputs[run], dict) or set(outputs[run]) != {port}:
            raise ValueError(f"unexpected output ports for {run}")
        expected = block(fixture, run)["output"] if oracle == "block" else attention(fixture, run)
        largest = max(largest, check_vectors(outputs[run][port], expected))
    return {**fingerprints, "verified_tokens": sum(map(len, fixture.streams.values())),
            "max_abs_error": largest, "atol": 1e-5, "rtol": 1e-4}


def main():
    args = arguments()
    if args.command == "verify-demo":
        print(json.dumps(verify_demo(args.results, args.length)))
        return
    # Normalize line endings for a portable program fingerprint across Git checkouts.
    source = args.program.read_text(encoding="utf-8")
    program = parse(source, str(args.program))
    if args.command == "validate":
        print(f"OK: {args.program} ({len(program.rules)} rules)")
        return
    if args.command == "inspect":
        print(json.dumps({"input": program.input, "outputs": program.outputs, "states": program.states,
                          "parameters": program.parameters, "shapes": program.shapes,
                          "rules": [vars(rule) for rule in program.rules]}, indent=2))
        return
    if args.command == "replay":
        traffic = Traffic() if args.stats else None
        runs = replay(program, source.encode(), read_json(args.trace), traffic)
        print(json.dumps({"runs": runs, "traffic": traffic.report()} if traffic else runs))
        return
    fixture = load_fixture(args.fixture, program) if args.fixture else demo(program, args.length)
    if getattr(args, "four_streams", False):
        fixture = four_streams(fixture)
    fingerprints = {"program_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "fixture_sha256": fixture.digest()}
    if args.command == "verify":
        print(json.dumps(verify_component(read_json(args.results), program, fixture, fingerprints, args.oracle)))
        return
    if args.trace and args.results and args.trace.resolve() == args.results.resolve():
        raise ValueError("results and trace need separate files")
    inputs = {path.resolve() for path in (args.program, args.fixture, args.worker) if path}
    if any(path and path.resolve() in inputs for path in (args.trace, args.results)):
        raise ValueError("an output path would overwrite a program, fixture or worker")
    resident = args.command == "resident"
    if resident:
        from .resident import ResidentExecution

        execution = ResidentExecution(program, fixture, args.window, source.encode(), mirrored=args.mirrored)
    else:
        execution = Execution(program, fixture, args.window, source.encode())
    composed = any(rule.instance_path for rule in program.rules)
    if composed:
        execution.trace.update(fingerprints)
    pilot = StdioPilot(sys.stdin, sys.stdout) if args.policy == "stdio" else None
    try:
        with ExitStack() as stack:
            try:
                pool = stack.enter_context(WorkerPool(args.worker, 2))
            except (WorkerError, OSError) as exc:
                execution.worker_failure(exc)
            results = execution.run(pool, args.policy) if pilot is None else execution.run(pool, args.policy, pilot)
    finally:
        if args.trace:
            write_json(args.trace, execution.trace)
    if composed:
        results = {"version": 2, **fingerprints, "outputs": results}
    if args.results:
        write_json(args.results, results)
    summary = {"type": "done", "policy": args.policy, "tokens": execution.sent}
    if composed:
        summary.update(fingerprints)
    if resident:
        summary.update(mirrored=args.mirrored, **resident_stats(execution.resident))
    else:
        summary["cross_worker_operands"] = execution.transfers
        if composed:
            summary["traffic"] = execution.traffic.report()
    if pilot:
        pilot.send(summary)
    else:
        if not args.results:
            summary["outputs"] = results
        print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, WorkerError, EOFError, OSError) as exc:
        print(f"lisa: {exc}", file=sys.stderr)
        sys.exit(1)
