"""Recompute Fukuda's public deck-only hatch corner solutions with curved P2 elements."""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
import math
from pathlib import Path

import gmsh
import meshio
import numpy as np
from skfem import Basis, BilinearForm, ElementTriP2, ElementVector, FacetBasis, LinearForm
from skfem import asm, condense, solve
from skfem.helpers import ddot, sym_grad, trace
from skfem.io import from_meshio

DECK_BREADTH = 14_950.0
OPENING_BREADTH = 7_800.0
CROSS_DECK = 3_645.0
OPENING_LENGTH = 9_315.0
DECK_THICKNESS = 1.0
YOUNG = 21_000.0 * 9.80665
POISSON = 0.3
IMPOSED_DISPLACEMENT = 2.0


def deck_outline(horizontal_axis, vertical_axis, half_length):
    """Build the Fig. 18/41 symmetry sector, with its rounded cutout in the bottom right."""
    ell, b, B = CROSS_DECK, OPENING_BREADTH, DECK_BREADTH
    right = ell + half_length
    occ = gmsh.model.occ
    arc = occ.addEllipse(
        ell + horizontal_axis, b - vertical_axis, 0.0,
        horizontal_axis, vertical_axis, angle1=math.pi / 2, angle2=math.pi,
    )
    occ.synchronize()
    ends = gmsh.model.getBoundary([(1, arc)], oriented=False)
    horizontal, vertical = sorted(
        [tag for dim, tag in ends],
        key=lambda tag: gmsh.model.getValue(0, tag, [])[1],
        reverse=True,
    )
    corners = [(0.0, 0.0), (ell, 0.0), (right, b), (right, B), (0.0, B)]
    g, f, k, j, h = [occ.addPoint(x, y, 0.0) for x, y in corners]
    bottom = occ.addLine(g, f)
    side = occ.addLine(f, vertical)
    edge = occ.addLine(horizontal, k)
    loaded = occ.addLine(k, j)
    top = occ.addLine(j, h)
    left = occ.addLine(h, g)
    loop = occ.addCurveLoop([bottom, side, -arc, edge, loaded, top, left])
    deck = occ.addPlaneSurface([loop])
    occ.synchronize()
    return {"deck": deck, "arc": arc, "opening": [side, -arc, edge], "right": right}


def set_mesh_sizes(arc, near, far, radius=2400.0):
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    field = gmsh.model.mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "CurvesList", [arc])
    field.setNumber(distance, "Sampling", 250)
    size = field.add("Threshold")
    for key, value in {
        "InField": distance, "SizeMin": near, "SizeMax": far,
        "DistMin": 2 * near, "DistMax": radius,
    }.items():
        field.setNumber(size, key, value)
    field.setAsBackgroundMesh(size)


def quadratic_deck(c, d, half_length, near):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("Fukuda")
        outline = deck_outline(c, d, half_length)
        set_mesh_sizes(outline["arc"], near, max(110.0, near * 4))
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        element_tags, connectivity = gmsh.model.mesh.getElementsByType(9, outline["deck"])
        if len(element_tags) == 0 or len(connectivity) != 6 * len(element_tags):
            raise RuntimeError("Expected quadratic triangular elements")
        order = np.argsort(tags)
        conn = np.searchsorted(tags[order], connectivity).reshape(-1, 6)
        mesh = from_meshio(meshio.Mesh(xyz.reshape(-1, 3)[order], [("triangle6", conn)]))
        return mesh, outline["right"]
    finally:
        gmsh.finalize()


def evaluate(c, d, half_length, near, traction=False):
    mesh, right = quadratic_deck(c, d, half_length, near)
    element = ElementVector(ElementTriP2())
    basis = Basis(mesh, element, intorder=5)
    a = YOUNG / (1.0 + POISSON)
    b = POISSON * YOUNG / (1.0 - POISSON**2)

    @BilinearForm
    def work(u, v, _):
        eps_u, eps_v = sym_grad(u), sym_grad(v)
        return DECK_THICKNESS * (a * ddot(eps_u, eps_v) + b * trace(eps_u) * trace(eps_v))

    stiffness = asm(work, basis)
    left = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).all(["u^1"])
    bottom = basis.get_dofs(lambda x: np.isclose(x[1], 0.0)).all(["u^2"])
    loaded = basis.get_dofs(lambda x: np.isclose(x[0], right)).all(["u^1"])
    prescribed = np.zeros(basis.N)
    if traction:
        end = mesh.facets_satisfying(lambda x: np.isclose(x[0], right), boundaries_only=True)
        loaded_edge = FacetBasis(mesh, element, facets=end, intorder=5)

        @LinearForm
        def loading(v, _):
            return DECK_THICKNESS * 30.0 * v[0]

        rhs = asm(loading, loaded_edge)
        constrained = np.unique(np.r_[left, bottom])
    else:
        rhs = np.zeros(basis.N)
        prescribed[loaded] = IMPOSED_DISPLACEMENT
        constrained = np.unique(np.r_[left, bottom, loaded])
    displacement = solve(*condense(stiffness, rhs, x=prescribed, D=constrained))
    force = stiffness @ displacement
    free = np.setdiff1d(np.arange(basis.N), constrained)
    reaction = force[loaded].sum()
    mean_stress = reaction / (DECK_THICKNESS * (DECK_BREADTH - OPENING_BREADTH))
    opening_facets = mesh.facets_satisfying(
        lambda x: (x[0] >= CROSS_DECK - 1e-9) & (x[1] <= OPENING_BREADTH + 1e-9) & (x[1] > 1e-9),
        boundaries_only=True,
    )
    edge_basis = FacetBasis(mesh, element, facets=opening_facets, intorder=7)
    tangent = np.array([-edge_basis.normals[1], edge_basis.normals[0]])
    epsilon = sym_grad(edge_basis.interpolate(displacement))
    tangential = a * np.einsum("ifq,ijfq,jfq->fq", tangent, epsilon, tangent) + b * trace(epsilon)
    peak_location = np.unravel_index(tangential.argmax(), tangential.shape)
    peak = float(tangential[peak_location])
    peak_xy = edge_basis.global_coordinates()[:, peak_location[0], peak_location[1]]
    return {
        "arc_axes_mm": [c, d], "dist_sharp_corner_to_load_edge_mm": half_length,
        "arc_mesh_target_mm": near, "elements": int(mesh.nelements), "dofs": int(basis.N),
        "nominal_longitudinal_stress_MPa": float(mean_stress),
        "max_tangential_edge_stress_MPa": peak, "max_stress_xy_mm": peak_xy.tolist(),
        "concentration_factor": float(peak / mean_stress),
        "relative_free_residual": float(np.linalg.norm((force-rhs)[free]) / np.linalg.norm(force[loaded])),
        "horizontal_reaction_imbalance_N": float(force[left].sum() + reaction),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=float, nargs="+", default=[96, 48, 24, 12])
    parser.add_argument("--compact-1984-check", action="store_true")
    parser.add_argument("--uniform-traction-check", action="store_true")
    args = parser.parse_args()
    cases = [
        ("circular_1985", 1261., 1261., OPENING_LENGTH, 1.87),
        ("elliptical_1985", 1261., 505.7, OPENING_LENGTH, 1.62),
    ]
    if args.compact_1984_check:
        cases.append(("circular_1984", 350., 350., 3000., None))
    results = {}
    for name, c, d, length, published in cases:
        rows = []
        for h in args.sizes:
            response = evaluate(c, d, length, h, traction=args.uniform_traction_check)
            rows.append(response)
            print(name, h, response["elements"], response["concentration_factor"],
                  response["max_tangential_edge_stress_MPa"], flush=True)
        results[name] = {"published_concentration_factor": published, "levels": rows}
    out = {
        "references": ["https://doi.org/10.14856/wjsna.69.0_199", "https://doi.org/10.14856/wjsna.68.0_191"],
        "reference_1985": "Fig. 18 dimensions and elastic properties; Fig. 41 longitudinal section KJ and stress comparison.",
        "reference_1984": "Fig. 20 displacement applied at AI and Fig. 22 circular-corner edge stress.",
        "dimensions_mm": {"deck_breadth": DECK_BREADTH, "hatch_half_breadth": OPENING_BREADTH,
                          "cross_deck_half_length": CROSS_DECK, "thickness": DECK_THICKNESS},
        "material": {"young_MPa": YOUNG, "poisson": POISSON},
        "boundary": {"left": "u_x=0", "bottom": "u_y=0",
                     "loaded_right": "uniform longitudinal stress 30 MPa" if args.uniform_traction_check
                     else "u_x=2 mm, u_y free"},
        "results": results,
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
