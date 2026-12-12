"""Compare fixed H16 with locality and earliest finish on the resident four-head block."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lisa.fixture import four_streams, load_fixture
from lisa.language import parse
from lisa.pilot_models import ask_ollama, ollama_running_models
from lisa.resident import ResidentExecution
from lisa.sim_clock import Landscape
from lisa.workers import WorkerPool


MODEL = "gpt-oss:20b"
SCALE = 10000
WINDOW = 2
REPEATS = 3


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def is_resident_pilot(model):
    if not isinstance(model, dict):
        return False
    size = model.get("size")
    return (model.get("name") == MODEL and bool(model.get("digest"))
            and type(size) is int and size > 0 and model.get("size_vram") == size)


def warm_pilot():
    schema = {"type": "object", "properties": {"ready": {"type": "boolean"}}, "required": ["ready"]}
    if ask_ollama(MODEL, 'Return {"ready":true}.', schema) != {"ready": True}:
        raise RuntimeError("model warm-up failed")
    for model in ollama_running_models():
        if is_resident_pilot(model):
            return model
    raise RuntimeError("Ollama did not report the complete pilot in GPU memory")


def grid():
    for variant in (1, 2):
        for policy in ("locality", "earliest"):
            yield variant, policy, 1
    for repeat in range(1, REPEATS + 1):
        for variant in ((1, 2) if repeat % 2 else (2, 1)):
            yield variant, MODEL, repeat


def main():
    from lisa.resident_audit import audit
    from lisa.resident_policy import make_policy
    from lisa.resident_sim import simulate_resident

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage", choices=("controls", "all", "audit"), default="all")
    parser.add_argument("--worker", type=Path, default=ROOT / "build/lisa-worker")
    args = parser.parse_args()
    directory = args.directory
    if args.stage != "audit":
        directory.mkdir(parents=True, exist_ok=True)
    path = ROOT / "examples/block-four.lisa"
    source = path.read_text(encoding="utf-8").encode()
    program = parse(source.decode(), str(path))
    base = load_fixture(ROOT / "examples/block-four-five.json", program)
    fixture = four_streams(base)
    fingerprints = {"program_sha256": hashlib.sha256(source).hexdigest(),
                    "fixture_sha256": fixture.digest()}
    config_path = directory / "calibration.json"
    with zipfile.ZipFile(ROOT / "examples/traces/heterogeneous-five.zip") as archive:
        old_costs = json.loads(archive.read("calibration.json"))["costs"]
    expected = {**fingerprints, "base_fixture_sha256": base.digest(), "repeats": 9,
                "unit_s": SCALE * statistics.median(old_costs.values())}
    if args.stage != "audit":
        expected["worker_sha256"] = hashlib.sha256(args.worker.read_bytes()).hexdigest()
    if not config_path.exists() and args.stage != "audit":
        from lisa.resident_calibration import calibrate_resident
        costs = calibrate_resident(program, base, source, args.worker, repeats=9)
        save(config_path, dict(expected, costs=costs))
    config = json.loads(config_path.read_text())
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("calibration does not match this experiment")

    rows = []
    model_info = None
    for variant, name, repeat in grid():
        pilot = name == MODEL
        if args.stage == "controls" and pilot:
            continue
        tag = f"D{variant}-{'H16' if pilot else name}-r{repeat}"
        path = directory / f"{tag}.json"
        landscape = Landscape("D", config["costs"], SCALE, "w1", variant, unit_s=config["unit_s"])
        spec = {"variant": variant, "policy": name, "horizon": 16 if pilot else 0,
                "charge_calls": pilot, "repeat": repeat}
        if path.exists() or args.stage == "audit":
            case = json.loads(path.read_text())
        else:
            if pilot and model_info is None:
                model_info = warm_pilot()
            execution = ResidentExecution(program, fixture, WINDOW, source)
            execution.trace.update(fingerprints)
            policy = make_policy(name)
            print(f"{tag} démarré", flush=True)
            with WorkerPool(args.worker, 2) as pool:
                start = time.perf_counter()
                report = simulate_resident(execution, pool, landscape, policy, charge_calls=pilot)
                wall_s = time.perf_counter() - start
            case = dict(**spec, calls=policy.calls, report=report, trace=execution.trace,
                        outputs=execution.outputs(), wall_s=wall_s, landscape=landscape.describe(),
                        model_info=model_info if pilot else None)
            # Keep completed live decisions even if an offline verification fails.
            save(path, case)
        if case["landscape"] != landscape.describe() or any(case[k] != v for k, v in spec.items()):
            raise ValueError(f"{tag}: case and experiment differ")
        if pilot and not is_resident_pilot(case.get("model_info")):
            raise ValueError(f"{tag}: missing GPU model evidence from warm-up")
        metrics = audit(case, source, program, fixture)
        row = dict(case_id=tag, variant=variant, repeat=repeat, **metrics)
        if rows and row["output_sha256"] != rows[0]["output_sha256"]:
            raise ValueError(f"{tag}: policies produced different FP32 outputs")
        rows.append(row)
        print(f"{tag}  {row['tokens_per_s']:.5f} tokens/s  {row['pilot_calls']} appels", flush=True)
    target = directory / ("controls.csv" if args.stage == "controls" else "comparison.csv")
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
