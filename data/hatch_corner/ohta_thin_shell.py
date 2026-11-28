"""Independent shell model for the thin coaming solution of Ohta (1939), Fig. 4(b)."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

TENSION = 1.0
YOUNG = 206000.0
POISSON = 0.3


@dataclass(frozen=True)
class Dimensions:
    radius: float
    plate_thickness: float
    coaming_thickness: float
    collar_half_height: float


def refine_axis(cuts, multiplier):
    return np.r_[*[np.linspace(a, b, multiplier, endpoint=False) for a, b in zip(cuts[:-1], cuts[1:])],
                 cuts[-1]]


def make_mesh(angular, refine, outer, section, stretch):
    """A quarter deck and the two axial halves of the attached coaming."""
    angles = np.linspace(0.0, math.pi / 2.0, angular + 1)
    radial_stations = refine_axis([0, 0.015, 0.035, 0.065, 0.11, 0.18, 0.3, 0.5,
                                   0.8, 1.2, 2.0, 3.2, 5.0, 7.5, 10, outer-1], refine)
    length = section.collar_half_height / section.radius
    axial_stations = refine_axis(np.array([0, 0.018, 0.042, 0.075, 0.12, 0.19, 0.29, 0.43,
                                          0.65, 0.95, 1.35, 2.0]) * length / 2, refine)
    if np.any(np.diff(radial_stations) <= 0) or np.any(np.diff(axial_stations) <= 0):
        raise ValueError("Far boundary and coaming length must exceed mesh transition stations")
    radius_by_angle = section.radius * (1.0 + stretch * np.cos(angles)**2)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    origin_curve = radius_by_angle[:, None] * directions
    deck_nodes = [np.c_[
        origin_curve + fraction * (outer * section.radius * directions - origin_curve),
        np.zeros(len(angles)),
    ] for fraction in radial_stations / (outer-1)]
    collar_nodes = [np.c_[origin_curve, np.full(len(angles), section.radius * z)]
                    for z in np.r_[-axial_stations[:0:-1], axial_stations[1:]]]
    points = np.vstack([*deck_nodes, *collar_nodes])
    n_angle = len(angles)
    deck_ids = np.arange(1, 1+n_angle*len(deck_nodes)).reshape(-1, n_angle)
    raw_coaming = np.arange(deck_ids.max()+1, len(points)+1).reshape(-1, n_angle)
    halves = len(axial_stations) - 1
    coaming_ids = np.vstack([raw_coaming[:halves], deck_ids[:1], raw_coaming[halves:]])
    deck_quads = np.stack([deck_ids[:-1,:-1], deck_ids[1:,:-1], deck_ids[1:,1:], deck_ids[:-1,1:]], axis=-1)
    coam_quads = np.stack([coaming_ids[:-1,:-1], coaming_ids[:-1,1:],
                           coaming_ids[1:,1:], coaming_ids[1:,:-1]], axis=-1)
    # Project the stresses at infinity on the normal to the outer circular edge.
    gauss, weights = np.polynomial.legendre.leggauss(6)
    left, right = angles[:-1], angles[1:]
    middle, half_step = (left+right)/2, (right-left)/2
    theta = middle[:, None] + half_step[:, None] * gauss
    loads = np.zeros((2,n_angle))
    density = TENSION * section.plate_thickness * section.radius * outer
    direction = np.array([np.cos(theta), np.sin(theta)])
    forces = weights * direction * half_step[:, None] * density
    loads[:, :-1] += forces @ ((1-gauss)/2)
    loads[:, 1:] += forces @ ((1+gauss)/2)
    if np.max(abs(loads.sum(axis=1)-density)) > 1e-10 * density:
        raise ValueError("Outer traction integration was not exact")
    return points, deck_quads.reshape(-1, 4), coam_quads.reshape(-1, 4), deck_ids, loads


def write_cards(file, name, labels):
    file.write(f"*Nset,nset={name}\n")
    for i in range(0, len(labels), 12):
        file.write(", ".join(map(str, labels[i:i+12]))+"\n")


def prepare(folder, angular, refine, outer, collar, stretch, loading):
    published = loading == "ohta1938"
    if published and stretch != 0:
        raise ValueError("The published axisymmetric reference uses a circular join")
    section = Dimensions(3810.,25.4,109.22,889.) if published else Dimensions(1000.,10.,20.,1000.*collar)
    points, deck, coam, ids, loads = make_mesh(angular, refine, outer, section, stretch)
    deck_node_count = ids.max()
    all_coam_nodes = np.r_[ids[0], np.arange(deck_node_count+1,len(points)+1)]
    anchors = np.arange(len(points)+1,len(points)+angular+2)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "case.inp").open("w", encoding="ascii") as f:
        f.write("*Heading\nOhta circular coaming. Quarter model.\n*Node\n")
        all_points = np.vstack([points, 0.9*points[ids[0]-1]]) if published else points
        for n, p in enumerate(all_points, start=1):
            f.write(f"{n}, {p[0]:.12g}, {p[1]:.12g}, {p[2]:.12g}\n")
        count = 1
        for label, elements in [("Deck", deck), ("Coaming", coam)]:
            f.write(f"*Element,type=S4,elset={label}\n")
            for el in elements:
                f.write(f"{count}, {el[0]},{el[1]},{el[2]},{el[3]}\n")
                count += 1
        if published:
            # At the plate depth the cylinder also carries hoop membrane
            # stress, which supplies the finite-depth term in Ohta's Eq. (7).
            k_line = (section.plate_thickness*YOUNG*section.coaming_thickness
                      / ((1-POISSON**2)*section.radius**2))
            k_node = k_line*section.radius*math.pi/(2*angular)
            spring_ends = [
                ("JoinCorrectionInterior", slice(1,-1), k_node),
                ("JoinCorrectionEnd", np.array([0,-1]), k_node/2.0),
            ]
            for label, subset, stiffness in spring_ends:
                f.write(f"*Element,type=SPRINGA,elset={label}\n")
                for a, b in zip(ids[0][subset], anchors[subset]):
                    f.write(f"{count},{a},{b}\n")
                    count += 1
                f.write(f"*Spring,elset={label}\n\n{stiffness:.12g}\n")
        f.write(f"*Material,name=Steel\n*Elastic\n{YOUNG},{POISSON}\n"
                "*Orientation,name=DeckAxes,definition=coordinates\n1.,0.,0.,0.,1.,0.\n3,0.\n"
                f"*Shell Section,elset=Deck,material=Steel,orientation=DeckAxes\n{section.plate_thickness},3\n"
                f"*Shell Section,elset=Coaming,material=Steel\n{section.coaming_thickness},3\n")
        write_cards(f, "Xsym", (np.flatnonzero(np.abs(points[:,0]) < 1e-8)+1).tolist())
        write_cards(f, "Ysym", (np.flatnonzero(np.abs(points[:,1]) < 1e-8)+1).tolist())
        write_cards(f, "Anchor", [int(ids[-1, 0])])
        if published:
            write_cards(f, "CoamingNodes", all_coam_nodes.tolist())
            write_cards(f, "CorrectionGround", anchors.tolist())
        f.write("*Boundary\nXsym, XSYMM\nYsym, YSYMM\nAnchor,3,3,0.\n")
        if published:
            f.write("CoamingNodes,3,3,0.\nCorrectionGround,1,3,0.\n")
        f.write("*Step,name=Tension,perturbation\n*Static\n*Cload\n")
        for d in range(2 if published else 1):
            for n, force in zip(ids[-1], loads[d]):
                f.write(f"{n},{d+1},{force:.12g}\n")
        f.write("*Output,field\n*Node Output\nU,RF\n*Element Output,elset=Deck,directions=YES\nS\n*End Step\n")
    theta = np.linspace(0, math.pi / 2, angular+1)
    r = section.radius * (1+stretch*np.cos(theta)**2)
    r_prime = -section.radius * stretch * np.sin(2 * theta)
    tx = r_prime*np.cos(theta) - r*np.sin(theta)
    ty = r_prime*np.sin(theta) + r*np.cos(theta)
    arclength_derivative = np.hypot(tx, ty)
    tangent_by_label = {int(i):[a, x, y] for i, a, x, y in zip(ids[0], np.rad2deg(theta),
                              tx/arclength_derivative, ty/arclength_derivative)}
    memo = {
        "source_doi": "10.2534/jjasnaoe1903.1938.63_15" if published else "10.2534/jjasnaoe1903.1939.5",
        "benchmark": "Practical example, p. 22-23; Eq. (17)." if published
        else "Section 5 and Fig. 4(b); r0/t_deck=100; r0/t_coaming=50.",
        "scope": "Equibiaxial load; restrained axial strain and the joint correction from Eq. (7)." if published
        else "Uniaxial load with unrestricted axial strain; long coaming and finite large disk.",
        "angle_intervals": angular, "mesh_refinement": refine,
        "outer_radius_over_inner": outer,
        "coaming_half_height_over_radius": section.collar_half_height/section.radius,
        "radius_mm": section.radius, "deck_t_mm": section.plate_thickness, "coaming_t_mm": section.coaming_thickness,
        "young_MPa": YOUNG, "poisson": POISSON, "loading": loading,
        "stress_at_infinity_MPa": TENSION, "stretch": stretch, "total_quarter_force_N": float(loads[0].sum()),
        "nodes": len(points), "deck_elements": len(deck), "coaming_elements": len(coam),
        "tangent_by_label": tangent_by_label,
    }
    (folder / "input.json").write_text(json.dumps(memo, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--angular", type=int, default=64)
    parser.add_argument("--refine", type=int, default=2)
    parser.add_argument("--outer", type=float, default=20.0)
    parser.add_argument("--half-height", type=float, default=2.0)
    parser.add_argument("--stretch", type=float, default=0)
    parser.add_argument("--loading", choices=("uniaxial", "ohta1938"), default="uniaxial")
    args = parser.parse_args()
    prepare(args.directory, args.angular, args.refine, args.outer, args.half_height, args.stretch, args.loading)
