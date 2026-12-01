"""Check the three recorded area-cap optimizations and optionally rerun their FE assessments."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(measured, expected, tolerance=2.e-10):
    assert math.isclose(measured, expected, rel_tol=tolerance, abs_tol=tolerance), (measured, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--recompute-fe", type=Path, metavar="BENCHMARK_DIR",
                        help="Use the model.json and independent_fe.py from the cantilever dataset")
    args = parser.parse_args()
    root = args.data
    summary = read(root / "area_tradeoff.json")
    rows = summary["cases"]
    assert [x["area_cap"] for x in rows] == [180, 200, 220]
    for row in rows:
        cap = row["area_cap"]
        trial = read(root / f"allowance_{cap}.json")
        end = trial["endpoint"]
        y = end["y"]
        assert row["heights"] == y
        assert trial["state_records"][0]["y"] == [6.] * 9
        assert trial["state_records"][-1] == end
        assert trial["analysis_longitudinal_spans"] == 14 and trial["analysis_transverse_spans"] == 1
        weights = [2.1875, 3.28125, 3.90625, 3.75, 3.75, 3.75, 3.90625, 3.28125, 2.1875]
        close(sum(w * h for w, h in zip(weights, y, strict=True)), cap)
        close(row["area"], cap)
        assert all(1.5 - 1.e-8 <= x <= 10 + 1.e-8 for x in y)
        close(end["tip"] / trial["initial_displacement"], row["normalized_tip"])
        assert trial["counted_states_including_fresh_endpoint"] == row["states"] == len(trial["state_records"])
        assert row["normalized_stationarity"] == trial["normalized_stationarity"] < 1.e-5
        assert abs(row["FE_56x10_normalized_tip"] - row["FE_112x16_normalized_tip"]) < 6.e-5
    assert [x["normalized_tip"] for x in rows] == sorted((x["normalized_tip"] for x in rows), reverse=True)

    with (root / "area_tradeoff.csv").open(newline="", encoding="utf-8") as f:
        output = list(csv.DictReader(f))
    assert len(output) == 3
    for source, report in zip(output, rows, strict=True):
        for key, val in source.items():
            close(float(val), report[key])
    with (root / "area_tradeoff_profiles.csv").open(newline="", encoding="utf-8") as f:
        output = list(csv.DictReader(f))
    assert len(output) == 241 and len(output[0]) == 4
    close(float(output[0]["x"]), 0.)
    close(float(output[-1]["x"]), 30.)
    for key, row in zip(tuple(output[0])[1:], rows, strict=True):
        close(float(output[0][key]), row["heights"][0])
        close(float(output[-1][key]), row["heights"][-1])

    if args.recompute_fe:
        folder = args.recompute_fe
        model = read(folder / "model.json")
        spec = importlib.util.spec_from_file_location("independent_fe", folder / "independent_fe.py")
        fe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fe)
        initial = model["geometry"]["upper_edge"]["initial_y_controls"]
        for nx, ny in [(8, 10), (16, 16)]:
            base = fe.solve(model, initial, nx, ny)["signed_lower_tip_displacement"]
            for row in rows:
                fresh = fe.solve(model, row["heights"], nx, ny)["signed_lower_tip_displacement"]
                close(fresh / base, row[f"FE_{7 * nx}x{ny}_normalized_tip"])
    print("Verified the three area limits, endpoint records, profile exports and normalized responses.")


if __name__ == "__main__":
    main()
