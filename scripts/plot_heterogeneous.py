"""Plot the measured D scenario from comparison.csv (optional dependency: matplotlib)."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with args.comparison.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["scenario"] == "D" and r["fast_worker"] == "w1"]
    scales = sorted({int(r["scale"]) for r in rows})
    baseline = {int(r["scale"]): float(r["makespan_s"]) for r in rows if r["policy"] == "locality"}
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, horizon, color in (("Fin estimée", 0, "#3d7365"), ("gpt-oss H16", 16, "#3156ac"),
                                   ("gpt-oss H4", 4, "#b8551f")):
        values = []
        for scale in scales:
            sample = [baseline[scale] / float(r["makespan_s"]) for r in rows
                      if int(r["scale"]) == scale and int(r["horizon"]) == horizon
                      and (r["policy"] == "earliest" or r["charge_calls"] == "True")]
            values.append(median(sample))
            if len(sample) > 1:
                axis.vlines(scale, min(sample), max(sample), colors=color, linewidth=4, alpha=0.45)
        axis.plot(scales, values, marker="o", label=label, color=color, linewidth=1.8)
    axis.axhline(1, color="#555555", linewidth=1, linestyle="--", label="Localité")
    axis.set(xscale="log", yscale="log", xlabel="Échelle des durées de calcul, de transfert et de coupure",
             ylabel="Temps de la localité / temps de la politique",
             title="Deux workers de vitesses 1 et 4, lien temporairement coupé")
    axis.xaxis.set_major_locator(FixedLocator(scales))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"×{int(x):,}".replace(",", " ")))
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="lower right")
    fig.savefig(args.figure, dpi=160)


if __name__ == "__main__":
    main()
