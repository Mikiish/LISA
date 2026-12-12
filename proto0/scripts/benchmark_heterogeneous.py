"""Reproduce the two-worker, five-token fault and scheduling experiment on Linux."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lisa.driver import Execution
from lisa.fixture import four_streams, load_fixture
from lisa.language import parse
from lisa.pilot_models import ask_ollama
from lisa.sim_audit import audit_case
from lisa.sim_clock import Landscape
from lisa.sim_policy import make_policy
from lisa.simulation import calibrate, simulate
from lisa.workers import WorkerPool


MODEL = "gpt-oss:20b"
WINDOW = 2
REPEATS = 9


def batch_grid():
    for scenario, variant, repetitions in (("B", 1, 1), ("D", 1, 6), ("D", 2, 4)):
        common = dict(scenario=scenario, scale=10000, fast_worker="w1", variant=variant, window=WINDOW)
        yield dict(common, policy="earliest", horizon=0, charge_calls=False, early_link=False, repeat=1)
        for repeat in range(1, repetitions + 1):
            for early in ((False, True) if repeat % 2 else (True, False)):
                yield dict(common, policy=MODEL, horizon=16, charge_calls=True, early_link=early, repeat=repeat)


def grid():
    # Variant 0 is available for unit tests. Use the other change points in the campaign.
    # Seconds on the control plane always keep their actual scale.
    profiles = [(s, 1, "w1") for s in "ABCD"]
    profiles += [("D", 1000, "w1"), ("D", 10000, "w1"), ("D", 10000, "w0")]
    for i, (scenario, scale, fast) in enumerate(profiles):
        common = dict(scenario=scenario, scale=scale, fast_worker=fast, variant=1, window=WINDOW)
        for policy in ("locality", "earliest"):
            yield dict(common, policy=policy, horizon=0, charge_calls=False)
        for charged in (False, True):
            horizons = (4, 16) if (i + int(charged)) % 2 else (16, 4)
            for horizon in horizons:
                yield dict(common, policy=MODEL, horizon=horizon, charge_calls=charged)
    # Label inversion controls at calibrated speed.
    for scenario in "BD":
        for policy in ("locality", "earliest"):
            yield dict(scenario=scenario, scale=1, fast_worker="w0", variant=1, window=WINDOW,
                       policy=policy, horizon=0, charge_calls=False)
    # Repeat the net decisions on the longest incident before interpreting H4 as a batch policy.
    for repeat, horizons in ((2, (4, 16)), (3, (16, 4))):
        for horizon in horizons:
            yield dict(scenario="D", scale=10000, fast_worker="w1", variant=1, window=WINDOW,
                       policy=MODEL, horizon=horizon, charge_calls=True, repeat=repeat)


def label(spec):
    scheduling = spec["policy"] if not spec["horizon"] else "h%d-%s" % (
        spec["horizon"], "net" if spec["charge_calls"] else "gross")
    name = f"{spec['scenario']}-x{spec['scale']}-{spec['fast_worker']}-{scheduling}"
    if spec["variant"] == 2:
        name += "-3cuts"
    if spec.get("early_link"):
        name += "-link"
    return f"{name}-r{spec['repeat']}" if "repeat" in spec else name


def save(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    partial.replace(path)


def batch_calibration(path, base_digest, fingerprints, worker_sha256, audit):
    """Keep the original single-stream timing model and pin the worker running this batch."""
    with zipfile.ZipFile(ROOT / "examples/traces/heterogeneous-five.zip") as archive:
        reference = json.loads(archive.read("calibration.json"))
    if (reference["fixture_sha256"] != base_digest
            or reference["program_sha256"] != fingerprints["program_sha256"]):
        raise ValueError("reference calibration belongs to a different block or base fixture")
    expected = dict(reference, base_fixture_sha256=base_digest, **fingerprints)
    if path.exists() or audit:
        config = json.loads(path.read_text(encoding="utf-8"))
        if "execution_worker_sha256" in config:
            expected["execution_worker_sha256"] = config["execution_worker_sha256"]
        if config != expected:
            raise ValueError("batch calibration differs from the reference campaign")
        if audit or "execution_worker_sha256" in config:
            return config
    if any((path.parent / (label(spec) + ".json")).exists() for spec in batch_grid()):
        if not path.exists():
            raise ValueError("missing batch calibration for existing results")
        # Older campaigns used the same binary for calibration and execution.
        return expected

    # A previous launch may have written only the historical calibration before failing.
    config = dict(expected, execution_worker_sha256=worker_sha256)
    save(path, config)
    return config


def output_digest(outputs):
    digest = hashlib.sha256()
    for run in sorted(outputs):
        for token in outputs[run]["output"]:
            digest.update(struct.pack(f"<{len(token)}f", *token))
    return digest.hexdigest()


def batch_metrics(case, fixture):
    report = case["report"]
    outputs = case["outputs"]
    lengths = {run: len(tokens) for run, tokens in fixture.streams.items()}
    tokens = sum(lengths.values())
    launches = [row for row in report["timeline"] if row["event"] == "dispatch"]
    if (Counter(r["run"] for r in launches) != {run: 27 * n for run, n in lengths.items()}
            or {run: len(ports["output"]) for run, ports in outputs.items()} != lengths):
        raise ValueError("incomplete batch")
    # Native computations run for the last compute_s of each virtual reservation.
    # Count the actual overlap between different flows on the two virtual workers.
    by_worker = {w: [r for r in launches if r["worker"] == w] for w in ("w0", "w1")}
    overlap = 0.0
    j = 0
    for a in by_worker["w0"]:
        start = a["finish_s"] - a["compute_s"]
        while j < len(by_worker["w1"]) and by_worker["w1"][j]["finish_s"] <= start:
            j += 1
        for k in range(j, len(by_worker["w1"])):
            b = by_worker["w1"][k]
            start_b = b["finish_s"] - b["compute_s"]
            if start_b >= a["finish_s"]:
                break
            if a["run"] != b["run"]:
                overlap += min(a["finish_s"], b["finish_s"]) - max(start, start_b)
    if overlap <= 0:
        raise ValueError("workers never computed for different flows concurrently")
    early = [c for c in case["calls"] if c.get("renewal_reason") == "link" and c["rejection"] is None]
    return {"streams": len(lengths), "tokens": tokens, "dispatches": len(launches),
            "tokens_per_s": tokens / report["makespan_s"],
            "calls_per_token": len(case["calls"]) / tokens, "early_renewals": len(early),
            "early_reference_worker_changes": sum(c["link_certificate"]["change"] == "worker" for c in early),
            "early_model_pair_changes": sum(c["changed_next_pair"] for c in early),
            "early_model_worker_changes": sum(c["decision"]["worker"] != c["previous_decision"]["worker"]
                                              for c in early),
            "cross_flow_overlap_s": overlap}


def summarize(spec, case):
    report, calls = case["report"], case["calls"]
    traffic = report["traffic"]
    rows = [r for r in report["timeline"] if r["event"] == "dispatch"]
    accepted = [c for c in calls if c["rejection"] is None]
    return {"repeat": spec.get("repeat", 1), **spec, "calls": len(calls), "rejected": len(calls) - len(accepted),
            "changed_next_pair": sum(c.get("changed_next_pair") is True for c in accepted),
            "choices": json.dumps(Counter(c["choice"] for c in accepted), sort_keys=True),
            "observed_regimes": json.dumps(Counter(c["snapshot"]["telemetry"]["regime"]
                                                   for c in accepted), sort_keys=True),
            "makespan_s": report["makespan_s"], "consultation_s": report["consultation_s"],
            "compute_s": report["compute_s"], "transfer_s": report["transfer_s"],
            "w0_compute_s": sum(r["compute_s"] for r in rows if r["worker"] == "w0"),
            "w1_compute_s": sum(r["compute_s"] for r in rows if r["worker"] == "w1"),
            "cross_bytes": traffic["cross_worker_bytes"], "cross_operands": traffic["cross_worker_operands"],
            "w0_ops": traffic["placements"].get("w0", 0), "w1_ops": traffic["placements"].get("w1", 0),
            "outputs_sha256": output_digest(case["outputs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage", choices=("controls", "all", "audit"), default="all")
    parser.add_argument("--worker", type=Path, default=ROOT / "build/lisa-worker")
    parser.add_argument("--batch", action="store_true", help="four concurrent five-token streams, fixed/early H16")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    program_path = ROOT / "examples/block.lisa"
    source = program_path.read_text(encoding="utf-8").encode()
    program = parse(source.decode(), str(program_path))
    base = load_fixture(ROOT / "examples/block-five.json", program)
    fixture = four_streams(base) if args.batch else base
    fingerprints = {"program_sha256": hashlib.sha256(source).hexdigest(), "fixture_sha256": fixture.digest()}
    config_path = directory / "calibration.json"
    worker_sha256 = hashlib.sha256(args.worker.read_bytes()).hexdigest()
    warm = False
    rows = []
    with WorkerPool(args.worker, 2) as pool:
        if args.batch:
            config = batch_calibration(config_path, base.digest(), fingerprints, worker_sha256,
                                       args.stage == "audit")
        elif config_path.exists() or args.stage == "audit":
            config = json.loads(config_path.read_text(encoding="utf-8"))
        else:
            execution = Execution(program, fixture, WINDOW, source)
            costs = calibrate(execution, pool, REPEATS)
            config = dict(fingerprints, costs=costs, repeats=REPEATS, worker_sha256=worker_sha256)
            save(config_path, config)
        if any(config[key] != value for key, value in fingerprints.items()):
            raise ValueError("calibration belongs to a different workload")
        if config["repeats"] != REPEATS:
            raise ValueError("unexpected calibration sample count")
        campaign_worker = config["worker_sha256"]
        if args.batch:
            campaign_worker = config.get("execution_worker_sha256", campaign_worker)
        if campaign_worker != worker_sha256:
            if args.stage != "audit":
                raise ValueError("worker differs from campaign; use a new campaign directory")
            print("Auditing with a different native worker. Checking its FP32 outputs bit for bit.",
                  file=sys.stderr)
        costs = config["costs"]
        for spec in (batch_grid() if args.batch else grid()):
            if args.stage == "controls" and spec["horizon"]:
                continue
            name = label(spec)
            path = directory / (name + ".json")
            recorded = path.exists()
            if recorded or args.stage == "audit":
                case = json.loads(path.read_text(encoding="utf-8"))
            else:
                execution = Execution(program, fixture, WINDOW, source)
                execution.trace.update(fingerprints)
                landscape = Landscape(spec["scenario"], costs, spec["scale"], spec["fast_worker"], spec["variant"])
                description = landscape.describe()
                if spec["horizon"] and not warm:
                    ask_ollama(MODEL, 'Return {"ready":true}.', {"type":"object", "properties":{
                        "ready":{"type":"boolean"}}, "required":["ready"]})
                    warm = True
                policy = make_policy(spec["policy"], spec["horizon"] or 16, early_link=spec.get("early_link", False))
                report = simulate(execution, pool, landscape, policy, spec["charge_calls"])
                case = dict(spec, calls=policy.calls, report=report, trace=execution.trace,
                            outputs=execution.outputs(), landscape=description)
            if any(case[key] != value for key, value in spec.items()):
                raise ValueError(f"{name}: mismatched case")
            audit_case(case, source, program, fixture, costs, pool)
            row = summarize(spec, case)
            if args.batch:
                row.update(batch_metrics(case, fixture))
            if rows and row["outputs_sha256"] != rows[0]["outputs_sha256"]:
                raise ValueError(f"{name}: unequal FP32 outputs")
            if not recorded:
                save(path, case)
            rows.append(row)
            print(f"{name:25} {row['calls']:3} calls  {row['makespan_s']:.6f} s  "
                  f"{row['cross_bytes']} B", flush=True)
    filename = "controls.csv" if args.stage == "controls" else "comparison.csv"
    with (directory / filename).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
