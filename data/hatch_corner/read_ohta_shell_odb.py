"""Extract circumferential deck stresses on the common shell edge."""

from collections import defaultdict
import json
import sys

from abaqusConstants import ELEMENT_NODAL
from odbAccess import openOdb


def mean(values):
    return sum(values) / len(values)


def compare(path, settings):
    coordinates = settings["tangent_by_label"]
    odb = openOdb(path, readOnly=True)
    try:
        site = next(iter(odb.rootAssembly.instances.values()))
        values = odb.steps["Tension"].frames[-1].fieldOutputs
        stress = values["S"].getSubset(region=site.elementSets["DECK"]).getSubset(
            position=ELEMENT_NODAL, readOnly=True)
        if tuple(stress.componentLabels) != ("S11", "S22", "S33", "S12"):
            raise ValueError("Missing shell components at the deck edge")
        data = defaultdict(lambda: defaultdict(list))
        for sample in stress.values:
            node_label = str(sample.nodeLabel)
            if node_label not in coordinates:
                continue
            _, tx, ty = coordinates[node_label]
            s11, s22, _, s12 = sample.data
            tt = tx * tx * s11 + 2 * tx * ty * s12 + ty * ty * s22
            data[node_label][sample.sectionPoint.number].append(tt)
        stress_curve = []
        reference = settings["stress_at_infinity_MPa"]
        for label, face_data in data.items():
            indices = sorted(face_data)
            if len(indices) < 2:
                raise ValueError("Stress must be present on both shell faces")
            low, high = mean(face_data[indices[0]]), mean(face_data[indices[-1]])
            stress_curve.append({
                "angle_deg": coordinates[label][0],
                "concentration": (low + high) / (2 * reference),
                "top_bottom_difference_MPa": high-low,
            })
        stress_curve.sort(key=lambda row: row["angle_deg"])
        if len(stress_curve) != settings["angle_intervals"]+1:
            raise ValueError("Not every interface station was measured")
        reaction = sum(v.data[0] for v in values["RF"].values)
        return {
            "max": max(stress_curve, key=lambda row: row["concentration"]),
            "min": min(stress_curve, key=lambda row: row["concentration"]),
            "force_balance_N": reaction + settings["total_quarter_force_N"],
            "stress_curve": stress_curve,
        }
    finally:
        odb.close()


if __name__ == "__main__":
    with open(sys.argv[2]) as f:
        model = json.load(f)
    result = compare(sys.argv[1], model)
    model.pop("tangent_by_label")
    with open(sys.argv[3], "w") as f:
        json.dump({"input": model, "computed": result}, f, indent=2)
