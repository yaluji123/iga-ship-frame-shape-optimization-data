"""Extract and reproduce the connection-line and root nodal peak measures."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

MESHES = {"h32p5": 32.5, "h16p25": 16.25}
CASES = ("initial", "axis_100", "local_100", "axis_200", "local_200")
ROOT_TOLERANCE_MM = 1e-8


def mesh_and_nodes(root, key):
    folder = root / "finite_element" / key
    with np.load(folder / "mesh.npz") as m:
        deck = np.unique(m["triangles"])
        coaming = np.unique(m["quads"])
        joint = np.intersect1d(deck, coaming)
        at_root = coaming[np.abs(m["xyz"][coaming, 2]) <= ROOT_TOLERANCE_MM]
        np.testing.assert_array_equal(joint, at_root)
        return deck + 1, coaming + 1, joint + 1, m["q"].copy()


def extract(root, archive, destination, deck_fields):
    store = {}
    hashes = {}
    for suffix in MESHES:
        for name in CASES:
            key = f"{name}_{suffix}"
            deck, coaming, joint, _ = mesh_and_nodes(root, key)
            src = archive / key / "nodal_stress.json"
            raw = json.loads(src.read_text(encoding="utf-8"))
            pub = json.loads((root / "finite_element" / key / "result.json").read_bytes())
            plate = raw["plate_von_mises_MPa"]
            coaming_values = raw["coaming_von_mises_MPa"]
            assert raw["reaction_N"] == pub["computed"]["reaction_N"], key
            np.testing.assert_array_equal(deck_fields[key + "_node_labels"], deck)
            np.testing.assert_array_equal(np.array([plate[str(i)] for i in deck]),
                                          deck_fields[key + "_face_MPa"])
            np.testing.assert_array_equal(np.sort(np.fromiter(map(int, coaming_values), int)), coaming)
            store[key + "_node_labels"] = joint
            store[key + "_face_MPa"] = np.array([coaming_values[str(i)] for i in joint])
            hashes[key] = {
                "source_nodal_stress_sha256": sha256(src.read_bytes()).hexdigest(),
                "mesh_sha256": pub["mesh_sha256"],
                "input_sha256": pub["input_sha256"],
                "reaction_N": raw["reaction_N"],
            }
    np.savez_compressed(destination, **store)
    destination.with_name("junction_provenance.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf8")


def summarize(root, deck_fields, coaming_fields, report):
    rows = []
    for suffix, size in MESHES.items():
        for name in CASES:
            key = f"{name}_{suffix}"
            deck, _, joint, q = mesh_and_nodes(root, key)
            np.testing.assert_array_equal(deck_fields[key + "_node_labels"], deck)
            np.testing.assert_array_equal(coaming_fields[key + "_node_labels"], joint)
            deck_vm = deck_fields[key + "_face_MPa"][np.searchsorted(deck, joint)].mean(axis=1)
            coam_vm = coaming_fields[key + "_face_MPa"].max(axis=1)
            dmax, cmax = int(deck_vm.argmax()), int(coam_vm.argmax())
            rows.append(dict(
                shape=name, corner_size_mm=size, shared_nodes=len(joint),
                deck_joint_peak_MPa=float(deck_vm[dmax]), deck_joint_peak_node=int(joint[dmax]),
                deck_joint_peak_q=float(q[joint[dmax]-1]),
                coaming_root_peak_MPa=float(coam_vm[cmax]), coaming_root_peak_node=int(joint[cmax]),
                coaming_root_peak_q=float(q[joint[cmax]-1]),
            ))
    with report.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row["shape"], row["corner_size_mm"], f'{row["deck_joint_peak_MPa"]:.5f}',
              f'{row["coaming_root_peak_MPa"]:.5f}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hatch-root", type=Path, required=True)
    p.add_argument("--coaming-root-fields", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extract-from", type=Path)
    args = p.parse_args()
    with np.load(args.hatch_root / "fixed_distance_90mm" / "deck_face_stresses.npz") as deck:
        if args.extract_from is not None:
            extract(args.hatch_root, args.extract_from, args.coaming_root_fields, deck)
        with np.load(args.coaming_root_fields) as coaming:
            summarize(args.hatch_root, deck, coaming, args.output)


if __name__ == "__main__":
    main()
