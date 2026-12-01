"""Reproduce the fixed 90 mm hatch sampling check of Section 5.3.2."""

import argparse
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.optimize import minimize_scalar


SHAPES = ("initial", "axis_100", "local_100", "axis_200", "local_200")
SIZES = (16.25, 32.5)


def case_id(shape, size):
    return f"{shape}_h{str(size).replace('.', 'p')}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def deck_faces(field, nodes):
    values = field["plate_von_mises_MPa"]
    return np.array([values[str(node + 1)] for node in nodes], dtype=float)


def bundled_faces(bundle, identifier, nodes, expected_reaction):
    if not np.array_equal(bundle[identifier + "_node_labels"], nodes + 1):
        raise ValueError(f"{identifier}: deck labels differ from the published mesh")
    if abs(float(bundle[identifier + "_reaction_N"]) - expected_reaction) > 1e-6:
        raise ValueError(f"{identifier}: extracted reaction differs from the published response")
    return bundle[identifier + "_face_MPa"]


def one_case(geometry, hatch, model, q, shape, size, bundle, fields):
    identifier = case_id(shape, size)
    published = hatch / "finite_element" / identifier
    state = read_json(published / "result.json")
    mesh_path = published / "mesh.npz"
    mesh_hash = digest(mesh_path)
    if mesh_hash != state["mesh_sha256"]:
        raise ValueError(f"{identifier}: mesh hash differs from the recorded input")
    with np.load(mesh_path, allow_pickle=False) as mesh:
        coords = mesh["xyz"]
        nodes, inverse = np.unique(mesh["triangles"], return_inverse=True)
    xy = coords[nodes, :2]
    cells = inverse.reshape(-1, 3)
    edges = xy[cells[:, 1:]] - xy[cells[:, :1]]
    negative = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0] < 0
    cells[negative] = cells[negative][:, [0, 2, 1]]
    expected_reaction = state["computed"]["reaction_N"]
    if fields is None:
        stresses = bundled_faces(bundle, identifier, nodes, expected_reaction)
    else:
        field = read_json(fields / identifier / "nodal_stress.json")
        if abs(field["reaction_N"] - expected_reaction) > 1e-6:
            raise ValueError(f"{identifier}: extracted reaction differs from the published response")
        stresses = deck_faces(field, nodes)
    if stresses.shape != (len(nodes), 2) or not np.isfinite(stresses).all():
        raise ValueError(f"{identifier}: invalid nodal deck-face data")
    interp = LinearTriInterpolator(Triangulation(xy[:, 0], xy[:, 1], cells), stresses.mean(axis=1))
    parameters = model["geometry"][shape]["parameters"]
    material_points = np.asarray(geometry.deck_map(np.asarray(model["reference_deck_stations_mm"]), parameters)).T
    material = interp(*material_points.T)
    archived = np.asarray(state["computed"]["sample_von_mises_MPa"])
    count = len(q)
    if np.ma.is_masked(material) or len(archived) != 3 * count:
        raise ValueError(f"{identifier}: invalid material-following points")
    replay_error = float(np.max(np.abs(np.asarray(material) - archived[:count])))
    if replay_error > 1e-8:
        raise ValueError(f"{identifier}: original deck sampling differs by {replay_error:.3e} MPa")
    curve = geometry.curve(q, parameters)
    tangent = geometry.curve(q, parameters, 1)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]] / np.linalg.norm(tangent, axis=1)[:, None]
    fixed = interp(*(curve + 90 * normal).T)
    if np.ma.is_masked(fixed) or not np.isfinite(fixed).all():
        raise ValueError(f"{identifier}: an offset point lies outside the sampled deck")
    values = np.r_[np.asarray(fixed), archived[count:]]
    peak = int(fixed.argmax())
    old_peak = int(archived[:count].argmax())
    maximum = values.max()
    ks = float(maximum + 2 * np.log(np.exp(0.5 * (values - maximum)).sum()))
    distances = []
    for point, q0 in zip(material_points, q):
        dist = minimize_scalar(
            lambda t: np.linalg.norm(point - geometry.curve(t, parameters)),
            bounds=(max(geometry.LEFT_END, q0 - 0.35), min(geometry.RIGHT_END, q0 + 0.35)),
            method="bounded",
        )
        if not dist.success:
            raise ValueError(f"{identifier}: nearest-point estimate failed")
        distances.append(dist.fun)
    return {
        "shape": shape,
        "mesh_mm": size,
        "deck_peak_MPa": float(fixed[peak]),
        "ks_MPa": ks,
        "spatial_offset_peak_station": peak + 1,
        "spatial_offset_peak_q": float(q[peak]),
        "original_material_peak_station": old_peak + 1,
        "original_material_peak_q": float(q[old_peak]),
        "min_material_offset_mm": min(distances),
        "max_material_offset_mm": max(distances),
        "original_peak_material_offset_mm": distances[old_peak],
        "material_replay_residual_MPa": replay_error,
        "archive_mesh_sha256": mesh_hash,
    }


def replay(hatch, deck_archive, fields=None):
    hatch = hatch.resolve()
    sys.path.insert(0, str(hatch))
    import hatch_geometry as geometry

    model = read_json(hatch / "hatch_corner_results.json")
    q = np.asarray(model["sample_q"], dtype=float)
    if len(q) != 41:
        raise ValueError("Expected the 41 stations of the published study")
    result = []
    archive = np.load(deck_archive, allow_pickle=False) if fields is None else nullcontext()
    with archive as bundle:
        for size in SIZES:
            group = [one_case(geometry, hatch, model, q, shape, size, bundle, fields) for shape in SHAPES]
            initial = group[0]
            for row in group:
                row["ks_relief_percent"] = 100 * (1 - row["ks_MPa"] / initial["ks_MPa"])
                row["deck_peak_relief_percent"] = 100 * (1 - row["deck_peak_MPa"] / initial["deck_peak_MPa"])
            result.extend(group)
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hatch", type=Path, required=True, help="Path to data/hatch_corner in this dataset")
    parser.add_argument("--deck-faces", type=Path, default=here / "deck_face_stresses.npz")
    parser.add_argument("--fields", type=Path, help="Directory with case-ID subdirectories containing nodal_stress.json")
    parser.add_argument("--output", type=Path, default=Path("fixed_offset_replayed.csv"))
    args = parser.parse_args()
    rows = replay(args.hatch, args.deck_faces, args.fields)
    write_csv(args.output, rows)
    error = max(row["material_replay_residual_MPa"] for row in rows)
    print(f"Replayed {len(rows)} cases. Maximum material-following replay residual: {error:.3e} MPa.")


if __name__ == "__main__":
    main()
