"""Command-line entry point for the LISA prototype."""

import argparse
from contextlib import ExitStack
import json
import math
import sys
from pathlib import Path

from .driver import Execution, StdioPilot, replay
from .fixture import demo, load_fixture
from .language import parse
from .workers import WorkerError, WorkerPool


ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "attention.lisa"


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


def arguments():
    parser = argparse.ArgumentParser(prog="python3 -m lisa")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="check the DSL and its shape and causality rules")
    validate.add_argument("program", type=Path, nargs="?", default=EXAMPLE)
    run = sub.add_parser("run", help="start two persistent GGML CPU workers")
    run.add_argument("--program", type=Path, default=EXAMPLE)
    run.add_argument("--worker", type=Path, default=ROOT / "build" / "lisa-worker")
    run.add_argument("--window", type=int, default=2)
    inputs = run.add_mutually_exclusive_group()
    inputs.add_argument("--fixture", type=Path, help="private inputs and weights as JSON")
    inputs.add_argument("--length", type=nonnegative, default=5, help="number of demo tokens")
    run.add_argument("--policy", choices=("deterministic", "keys-first", "values-first", "stdio"),
                     default="deterministic")
    run.add_argument("--trace", type=Path, help="write the ordered logical journal")
    run.add_argument("--results", type=Path, help="write numerical outputs on the data plane")
    play = sub.add_parser("replay", help="verify the logical event order without loading tensors")
    play.add_argument("trace", type=Path)
    play.add_argument("--program", type=Path, default=EXAMPLE)
    verify = sub.add_parser("verify-demo", help="compare a demo result file with full causal attention")
    verify.add_argument("results", type=Path)
    verify.add_argument("--length", type=nonnegative, default=5)
    return parser.parse_args()


def verify_demo(path, length):
    from .oracle import attention

    program = parse(EXAMPLE.read_text(encoding="utf-8"), str(EXAMPLE))
    expected = attention(demo(program, length), "demo")
    supplied = read_json(path)
    rows = supplied["demo"]["output"]
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("unexpected number of output tokens")
    largest = 0.0
    for t, (got, want) in enumerate(zip(rows, expected)):
        if not isinstance(got, list) or len(got) != len(want):
            raise ValueError(f"wrong output shape at token {t}")
        for value, reference in zip(got, want):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"invalid value at token {t}")
            error = abs(value - reference)
            if error > 1e-5 + 1e-4 * abs(reference):
                raise ValueError(f"oracle mismatch at token {t}")
            largest = max(largest, error)
    return {"verified_tokens": length, "max_abs_error": largest, "atol": 1e-5, "rtol": 1e-4}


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
    if args.command == "replay":
        print(json.dumps(replay(program, source.encode(), read_json(args.trace))))
        return
    if args.trace and args.results and args.trace.resolve() == args.results.resolve():
        raise ValueError("results and trace need separate files")
    inputs = {path.resolve() for path in (args.program, args.fixture, args.worker) if path}
    if any(path and path.resolve() in inputs for path in (args.trace, args.results)):
        raise ValueError("an output path would overwrite a program, fixture or worker")
    fixture = load_fixture(args.fixture, program) if args.fixture else demo(program, args.length)
    execution = Execution(program, fixture, args.window, source.encode())
    pilot = StdioPilot(sys.stdin, sys.stdout) if args.policy == "stdio" else None
    try:
        with ExitStack() as stack:
            try:
                pool = stack.enter_context(WorkerPool(args.worker, 2))
            except (WorkerError, OSError) as exc:
                execution.worker_failure(exc)
            results = execution.run(pool, args.policy, pilot)
    finally:
        if args.trace:
            write_json(args.trace, execution.trace)
    if args.results:
        write_json(args.results, results)
    summary = {"type": "done", "policy": args.policy, "tokens": execution.sent,
               "cross_worker_operands": execution.transfers}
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
