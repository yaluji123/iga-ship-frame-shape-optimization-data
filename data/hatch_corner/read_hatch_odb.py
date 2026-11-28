"""Extract independently solved von Mises stresses from both shell faces."""

from collections import defaultdict
import json
from math import sqrt
import sys

from abaqusConstants import ELEMENT_NODAL
from odbAccess import openOdb


def group(stress, region):
    result = defaultdict(lambda: defaultdict(list))
    subset = stress.getSubset(region=region).getSubset(position=ELEMENT_NODAL,readOnly=True)
    if tuple(subset.componentLabels)!=("S11","S22","S33","S12"):
        raise ValueError("Expected planar shell stress")
    for value in subset.values:
        a,b,_,c = value.data
        result[value.nodeLabel][value.sectionPoint.number].append(sqrt(a*a+b*b-a*b+3*c*c))
    output = {}
    for node, faces in result.items():
        orders = sorted(faces)
        if len(orders)<2:
            raise ValueError("Both shell faces are required")
        output[node] = [sum(faces[k])/len(faces[k]) for k in (orders[0],orders[-1])]
    return output


if __name__ == "__main__":
    odb = openOdb(sys.argv[1], readOnly=True)
    try:
        site = next(iter(odb.rootAssembly.instances.values()))
        fields = odb.steps["Axial"].frames[-1].fieldOutputs
        right = sum(v.data[0] for v in fields["RF"].getSubset(region=site.nodeSets["RIGHT"]).values)
        balance = sum(v.data[0] for v in fields["RF"].values)
        data = {
            "plate_von_mises_MPa":group(fields["S"],site.elementSets["DECK"]),
            "coaming_von_mises_MPa":group(fields["S"],site.elementSets["COAMING"]),
            "reaction_N":right,"equilibrium_N":balance,
        }
        with open(sys.argv[2],"w") as f:
            json.dump(data,f)
    finally:
        odb.close()
