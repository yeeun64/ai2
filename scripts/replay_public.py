"""Recompute the published region contrasts with the bundled CPU inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from review_statistics import arrays, conditional_graph, grouped_fit


DATASETS = {
    "original_independent": "old_region_effects",
    "2d_independent": "old_region_effects",
    "long": "long_region_effects",
    "2d_long": "long_region_effects",
}
ENCODERS = ("dinov2", "clip")


def check_comparison(result, expected):
    np.testing.assert_allclose(result["raw_residual_delta"], expected["raw_residual_delta"], atol=2e-12, rtol=0)
    for key in ("positive_p", "photos", "exhibitions"):
        if result[key] != expected[key]:
            raise ValueError(f"Replay changed {key}")
    if "two_sided_p" in expected and result["two_sided_p"] != expected["two_sided_p"]:
        raise ValueError("Replay changed the two-sided conditional probability")


def verify_prospective_adjustment(notes, audit):
    expected = json.loads((audit / "proximity_multiplicity.json").read_text())
    values = {row["encoder"]: row["positive_p"][1] for row in notes if row["sample"] == "2d_long"}
    if not values:
        return
    prior = 0
    for index, encoder in enumerate(sorted(values, key=values.__getitem__)):
        adjusted = min(1, max(prior, (len(values) - index) * values[encoder]))
        if values[encoder] != expected[encoder]["p"] or adjusted != expected[encoder]["holm_p"]:
            raise ValueError("Replay changed the Holm-adjusted p value")
        prior = adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--sample", choices=DATASETS)
    args = parser.parse_args()
    audit = args.package / "audit"
    notes = []
    for sample, filename in DATASETS.items():
        if args.sample is not None and sample != args.sample:
            continue
        pack = json.loads((args.package / "datasets" / f"{sample}.json").read_text())
        expected = json.loads((audit / f"{filename}.json").read_text())[sample]
        graphs = None
        if sample.startswith("2d"):
            graphs = {band["photo_id"]: set(map(tuple, band["edges"])) for band in pack["bands"]}
        for encoder in ENCODERS:
            rows = pack["pairs"][encoder]
            _, y, _, _, _ = arrays(rows)
            predicted, _ = grouped_fit(rows, "bounded_rank")
            residual = y - predicted
            result = conditional_graph(rows, y, residual, graphs)
            check_comparison(result, expected[encoder]["comparison"])
            if sample == "long":
                qualified = {band["photo_id"] for band in pack["bands"] if band["proposals"] >= 4}
                selection = [i for i, row in enumerate(rows) if row["photo_id"] in qualified]
                subset = conditional_graph([rows[i] for i in selection], y[selection], residual[selection])
                check_comparison(subset, expected[encoder]["length_thresholds"]["4"])
            notes.append({"sample": sample, "encoder": encoder, "photos": result["photos"],
                          "exhibitions": result["exhibitions"], "raw_residual_delta": result["raw_residual_delta"],
                          "positive_p": result["positive_p"]})
    verify_prospective_adjustment(notes, audit)
    print(json.dumps({"status": "verified", "comparisons": notes}, indent=2), flush=True)


if __name__ == "__main__":
    main()
