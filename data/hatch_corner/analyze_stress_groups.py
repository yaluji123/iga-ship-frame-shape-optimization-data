"""Verify the hatch aggregate and compare the deck and coaming terms."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def result(folder):
    profiles = folder / "figure13_stress_profiles.csv"
    responses = folder / "table11_responses.csv"
    rows = defaultdict(list)
    for row in load_csv(profiles):
        rows[(row["shape"], float(row["corner_target_size_mm"]))].append(row)
    original = {(row["shape"], float(row["corner_target_size_mm"])): float(row["ks_MPa"]) for row in load_csv(responses)}
    if len(rows) != 10 or rows.keys() != original.keys():
        raise ValueError("Unexpected hatch response cases")
    values = {}
    residual = 0.0
    scale = 0.5
    shift = 65.0  # A common exponential shift keeps all comparisons on the same scale.
    for key, group in rows.items():
        if sorted(int(row["station_1based"]) for row in group) != list(range(1, 42)):
            raise ValueError(f"Incomplete registration for {key}")
        deck = math.fsum(math.exp(scale * (float(row["deck_vm_MPa"]) - shift)) for row in group)
        coaming = math.fsum(math.exp(scale * (float(row[face]) - shift)) for row in group
                           for face in ("coaming_face_1_vm_MPa", "coaming_face_2_vm_MPa"))
        ks = shift + math.log(deck + coaming) / scale
        residual = max(residual, abs(ks - original[key]))
        values[key] = {"deck_term": deck, "coaming_term": coaming, "ks_MPa": ks}
    if residual > 1e-10:
        raise ValueError(f"Registered stresses fail to reproduce KS: {residual}")
    comparison = []
    for mesh in (32.5, 16.25):
        for limit in (100, 200):
            axis, local = (values[f"{family}_{limit}", mesh] for family in ("axis", "local"))
            comparison.append({"mesh_mm": mesh, "seat_shift_mm": limit,
                               "KS_drop_axis_to_local_MPa": axis["ks_MPa"] - local["ks_MPa"],
                               "deck_term_change_percent": (local["deck_term"] / axis["deck_term"] - 1) * 100,
                               "coaming_term_change_percent": (local["coaming_term"] / axis["coaming_term"] - 1) * 100,
                               "axis_deck_fraction": axis["deck_term"] / (axis["deck_term"] + axis["coaming_term"])})
    return {"sample_count": sum(map(len, rows.values())), "maximum_error_MPa": residual,
            "definition": "Compare the contributions to the KS exponential sum using both coaming faces. A common shift cancels from all ratios.",
            "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (profiles, responses)},
            "comparisons": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.dumps(result(args.folder), indent=2, allow_nan=False) + "\n"
    args.output.write_text(report, encoding="utf-8")
    print(report)
