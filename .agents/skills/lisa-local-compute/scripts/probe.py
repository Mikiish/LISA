"""Verify compute resources visible to the current Linux process."""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path


def memory_kib():
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in {"MemTotal", "MemAvailable"}:
            fields[name] = int(value.split()[0])
    return fields


def cpu_ram_test():
    page = os.sysconf("SC_PAGE_SIZE")
    data = bytearray(8 * 1024**2)
    pages = len(data) // page
    for index in range(pages):
        data[page * index] = index % 251
    actual = sum(data[::page])
    cycles, tail = divmod(pages, 251)
    expected = cycles * (250 * 251 // 2) + tail * (tail - 1) // 2
    if actual != expected:
        raise ArithmeticError(f"page checksum {actual} != {expected}")
    return {"bytes_touched_by_page": len(data), "page_bytes": page, "checksum": actual}


def matmul_test(torch, device):
    # Each row of A repeats after seven rows; each column of B after five.
    # Integer products and all intermediate sums fit exactly in FP32.
    n = 512
    ids = torch.arange(n)
    a = ((ids[:, None] + 2 * ids[None, :]) % 7 - 3).to(torch.float32)
    b = ((3 * ids[:, None] + ids[None, :]) % 5 - 2).to(torch.float32)
    reference_tile = [
        [sum(((i + 2 * k) % 7 - 3) * ((3 * k + j) % 5 - 2) for k in range(n))
         for j in range(5)]
        for i in range(7)
    ]
    expected = torch.tensor(reference_tile)[ids[:, None] % 7, ids[None, :] % 5]
    a, b = a.to(device), b.to(device)
    out = torch.empty_like(a)

    def run():
        torch.mm(a, b, out=out)
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(3):
        run()
    samples = []
    for _ in range(15):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    err = (out.cpu() - expected).abs().max().item()
    if err != 0:
        raise ArithmeticError(f"{device} FP32 max_abs_error={err}")
    return {
        "shape_mnk": [n, n, n], "dtype": "float32", "strides_ab": list(a.stride()),
        "threads_cpu": torch.get_num_threads(), "max_abs_error": err,
        "median_ms": round(statistics.median(samples), 4), "warmups": 3, "repeats": 15,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "gpu", "all"], default="cpu")
    args = parser.parse_args()
    cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
    report = {
        "kernel": platform.release(), "python": sys.executable,
        "python_version": platform.python_version(),
        "cpu_model": next(line.split(":", 1)[1].strip() for line in cpu_info
                          if line.startswith("model name")),
        "logical_cpu_affinity": len(os.sched_getaffinity(0)), "memory_kib": memory_kib(),
        "kfd_visible": Path("/dev/kfd").exists(),
        "render_nodes": sorted(str(path) for path in Path("/dev/dri").glob("renderD*")),
        "dxg_visible": Path("/dev/dxg").exists(), "requested": args.device,
    }
    # Older consumers of the WSL probe read this field.
    report["vm_memory_kib"] = report["memory_kib"]
    try:
        import torch
    except (ImportError, OSError) as exc:
        torch = None
        report["torch_unavailable"] = str(exc)
    try:
        if args.device in {"cpu", "all"}:
            report["cpu_ram"] = cpu_ram_test()
        if torch is not None:
            report.update(torch_version=str(torch.__version__), hip_version=torch.version.hip)
            torch.set_num_threads(min(4, report["logical_cpu_affinity"]))
            if args.device in {"cpu", "all"}:
                report["cpu_matmul"] = matmul_test(torch, "cpu")
        if args.device in {"gpu", "all"}:
            if torch is None or not torch.version.hip or not torch.cuda.is_available():
                raise RuntimeError("The selected Python cannot execute PyTorch HIP on a GPU")
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            report["gpu"] = {"name": props.name, "architecture": props.gcnArchName,
                             "total_bytes": props.total_memory}
            report["gpu_matmul"] = matmul_test(torch, "cuda")
    except (RuntimeError, OSError, ArithmeticError, MemoryError) as exc:
        report["error"] = str(exc)
    print(json.dumps(report, ensure_ascii=False))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
