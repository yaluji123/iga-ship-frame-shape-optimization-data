"""Replay Ohta (1938), Eq. (17), and solve its published shell boundary model."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def published(r, tp, tc, l, nu):
    plate_ratio, coaming_ratio = tp/r, tc/r
    alpha = 1.316*l / math.sqrt(r*tc)
    inv_cosh = 0.0 if alpha > 350 else 1.0 / math.cosh(alpha)
    numerator = math.sin(alpha)*math.cos(alpha)*inv_cosh**2 + math.tanh(alpha)
    chi = numerator / (1 + math.cos(alpha)**2 * inv_cosh**2)
    denominator = plate_ratio*(coaming_ratio + 1 - nu)
    denominator += (2/3) * (alpha*tc/l)**3 * chi
    return 1 - (1 - nu)/(1+nu) * (1 - 2*plate_ratio/denominator)


def collar_stiffness(r, tc, l, young, nu, n):
    """Cubic Hermite FEM of the half collar with free end and zero slope at the join."""
    # Use nondimensional z/half-height to keep displacement and slope blocks scaled.
    bending = young*tc**3 / (12.0*(1.0-nu**2)) / l**3
    hoop = young*tc / ((1.0-nu**2)*r**2) * l
    a, w = np.polynomial.legendre.leggauss(4)
    s, weights = (a+1)/2, w/(2*n)
    h = 1/n
    shape = np.array([1-3*s**2+2*s**3, h*(s-2*s**2+s**3),
                      3*s**2-2*s**3, h*(-s**2+s**3)])
    second = np.array([-6+12*s, h*(-4+6*s), 6-12*s, h*(-2+6*s)]) / h**2
    local = bending * (second*weights) @ second.T + hoop * (shape*weights) @ shape.T
    dofs = 2*np.arange(n)[:, None] + np.arange(4)
    row = np.broadcast_to(dofs[:, :, None], (n, 4, 4)).ravel()
    col = np.broadcast_to(dofs[:, None, :], (n, 4, 4)).ravel()
    k = coo_matrix((np.tile(local.ravel(), n), (row, col)), shape=(2*n+2, 2*n+2)).tocsr()
    load = -k[2:,0].toarray().ravel()
    u = np.r_[1., 0., spsolve(k[2:,2:].tocsc(), load)]
    reaction = k @ u
    if np.linalg.norm(reaction[2:]) > 1e-7 * abs(reaction[0]):
        raise ValueError("Half-coaming equilibrium failed")
    return float(reaction[0])


def resulting_stress(r, tp, tc, l, young, nu, n):
    turning_stiffness = 2.0*collar_stiffness(r, tc, l, young, nu, n)
    edge_correction = tp * young*tc / ((1.0-nu**2)*r**2)
    xi = (turning_stiffness+edge_correction)*r/(young*tp)
    b = (1.0-(1.0-nu)*xi) / (1.0+(1.0+nu)*xi)
    return {"intervals": n, "line_stiffness_N_per_mm2": turning_stiffness+edge_correction,
            "radial_stress_ratio": 1.0-b, "hoop_stress_ratio": 1.0+b}


def evaluate():
    geometries = [
        {
            "label": "Published practical example", "radius": 150*25.4,
            "deck_t": 25.4, "coam_t": 4.3*25.4, "half_height": 35*25.4,
        },
        {
            "label": "Thin plate, 100 and 50 thickness ratios", "radius": 1000.,
            "deck_t": 10., "coam_t": 20., "half_height": 500.,
        },
    ]
    for g in geometries:
        r, tp, tc, l = [g[k] for k in ("radius", "deck_t", "coam_t", "half_height")]
        young, nu = 206000., .3
        g.update({
            "young_MPa": young, "poisson": nu,
            "ohta_eq17_hoop_stress_ratio": published(r, tp, tc, l, nu),
            "levels": [resulting_stress(r, tp, tc, l, young, nu, n) for n in (8, 16, 32, 64)],
        })
    return {
        "source": "Ohta (1938), Eqs. (4), (7)-(9) and (17); DOI 10.2534/jjasnaoe1903.1938.63_15",
        "model": "Infinite plane-stress plate under equibiaxial tension; symmetric collar with "
                 "free ends and zero axial strain; finite-thickness joint correction from Eq. (7).",
        "unit": "mm, N, MPa",
        "cases": geometries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = evaluate()
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    for c in data["cases"]:
        print(c["label"], "published Eq.(17):", c["ohta_eq17_hoop_stress_ratio"],
              "| numerical:", c["levels"][-1]["hoop_stress_ratio"])
