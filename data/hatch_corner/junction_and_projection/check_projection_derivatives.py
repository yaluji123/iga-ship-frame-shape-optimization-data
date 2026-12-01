"""Compare full and partially frozen hatch-model derivatives at the same state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import scipy
from scipy import linalg
from threadpoolctl import threadpool_limits

STEPS = (4e-4, 2e-4, 1e-4)
H_COMPLEX = 1e-26
RESPONSES = ("ks_MPa", "reaction_N")
VARIANTS = {
    "complete": (False, False),
    "freeze_stress": (True, False),
    "freeze_traction": (False, True),
    "freeze_both": (True, True),
}


def norm_errors(estimate, reference):
    return (np.linalg.norm(estimate - reference, axis=1)
            / np.linalg.norm(reference, axis=1)).tolist()


class CommonState:
    def __init__(self, iga, model, ratios):
        self.iga = iga
        self.model = model
        self.ratios = np.array(ratios, dtype=float)
        self.projections = []
        self.original_stress_map = iga.stress_map
        original_project = iga.project

        def capture(*args):
            result = original_project(*args)
            self.projections.append(result[1])
            return result

        with patch.object(iga, "project", side_effect=capture):
            k, stress, self.mode, _, bulk = model.assemble(self.ratios)
        if len(self.projections) != 2:
            raise RuntimeError("Expected separate deck and coaming projections.")
        scale = 1 / np.sqrt(k[:-1, :-1].diagonal())
        factor = linalg.lu_factor(scale[:, None] * k[:-1, :-1] * scale)
        free = -scale * linalg.lu_solve(factor, scale * k[:-1, -1])
        self.u = np.r_[free, 1.]
        self.reaction, reaction_du = model.reaction(bulk, self.u, True)
        self.ks, vm, values, exp = model.response(stress, self.u)
        a, b, shear = values.T
        d_vm = np.c_[a - b / 2, b - a / 2, 3 * shear] / vm[:, None]
        d_ks = d_vm * exp[:, None]
        ks_du = np.zeros_like(self.u)
        for part, op, indices in zip(np.split(d_ks, 3), stress, (model.idd, model.idc, model.idc)):
            ks_du[indices] += np.einsum("qi,qin->n", part, op)
        rhs = np.column_stack((ks_du[:-1], reaction_du[:-1]))
        self.adjoints = scale[:, None] * linalg.lu_solve(factor, scale[:, None] * rhs, trans=1)

    def differentiated_operators(self, ratio, freeze_stress, freeze_traction):
        # Patch the projection only at the point of use. The bulk projection and
        # its energy derivative are evaluated by the original assembly in every arm.
        deck, coaming = self.projections
        frozen_at = {}
        if freeze_stress:
            frozen_at[id(self.model.sample_deck)] = deck
            frozen_at[id(self.model.sample_coam)] = coaming
        if freeze_traction:
            frozen_at[id(self.model.deck_edge)] = deck

        def stress_map(field, projection, *args, **kwargs):
            return self.original_stress_map(field, frozen_at.get(id(field), projection), *args, **kwargs)

        with patch.object(self.iga, "stress_map", side_effect=stress_map):
            # Using the same eigenvector witness gives the full directional
            # Rayleigh derivative, including any change in the flux used here.
            return self.model.assemble(ratio, mode=self.mode)

    def slopes(self, freeze_stress, freeze_traction):
        slopes = []
        for perturbation in (1j * H_COMPLEX) * np.eye(len(self.ratios)):
            k, stress, _, _, bulk = self.differentiated_operators(
                self.ratios + perturbation, freeze_stress, freeze_traction
            )
            explicit = np.array([
                self.model.response(stress, self.u)[0].imag,
                self.model.reaction(bulk, self.u)[0].imag,
            ])
            slopes.append((explicit - self.adjoints.T @ (k.imag @ self.u)[:-1]) / H_COMPLEX)
        return np.column_stack(slopes)

    def independent_differences(self, step):
        slopes = []
        gaps = []
        for delta in step * np.eye(len(self.ratios)):
            minus = self.model.solve(self.ratios - delta, gradient=False)
            plus = self.model.solve(self.ratios + delta, gradient=False)
            slopes.append([(plus[key] - minus[key]) / (2 * step) for key in RESPONSES])
            gaps.extend([minus["calibration_spectral_gap"], plus["calibration_spectral_gap"]])
        return np.array(slopes).T, min(gaps)


def evaluate(iga, mdl, label, published, direction):
    print(f"{label}: assembling common equilibrium and adjoints", flush=True)
    state = CommonState(iga, mdl, published["ratio"])
    np.testing.assert_allclose([state.ks, state.reaction],
                               [published[key] for key in RESPONSES], rtol=2e-8, atol=2e-6)
    derivatives = {}
    for method, (stress, traction) in VARIANTS.items():
        slopes = state.slopes(stress, traction)
        derivatives[method] = slopes
        print(f"{label}: completed {method}", flush=True)
    trusted = mdl.solve(state.ratios)
    reference_original = np.array(
        [trusted["ks_derivative_MPa"], trusted["reaction_derivative_N"]]
    )
    np.testing.assert_allclose(derivatives["complete"], reference_original, rtol=1e-9, atol=2e-6)
    reference_steps = {}
    for step in STEPS:
        fd, gap = state.independent_differences(step)
        ref_norm = norm_errors(derivatives["complete"], fd)
        reference_steps[str(step)] = {
            "derivatives": fd.tolist(), "minimum_calibration_spectral_gap": gap,
            "relative_L2_error": {method: norm_errors(slope, fd) for method, slope in derivatives.items()},
        }
        print(f"{label}, h={step:g}: complete KS and reaction errors {ref_norm}", flush=True)
    if max(reference_steps[str(STEPS[-1])]["relative_L2_error"]["complete"]) > 1e-4:
        raise RuntimeError("The complete adjoint did not agree with fresh differenced equilibria.")
    return {
        "ratios": state.ratios.tolist(), "ks_MPa": float(state.ks), "reaction_N": float(state.reaction),
        "free_displacement_coefficients": int(mdl.n), "calibration_spectral_gap": float(state.mode[1]),
        "variants": {name: v.tolist() for name, v in derivatives.items()},
        "central_differences": reference_steps,
        "directional_KS_derivative_MPa": {
            name: float(v[0] @ direction) for name, v in derivatives.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hatch-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.hatch_root.resolve()))
    import hatch_iga as iga

    matched = args.hatch_root / "matched_search" / "adjoint_200mm.json"
    anchor = json.loads(matched.read_text(encoding="utf-8"))
    entries = [
        ("reference", anchor["starting_state"]),
        ("matched_adjoint_endpoint", anchor["verified_endpoint"]),
    ]
    direction = np.array([1., -1., 1., -1.]) / 2
    with threadpool_limits(limits=1):
        model = iga.Analysis(anchor["discretization_level"])
        results = {name: evaluate(iga, model, name, published, direction)
                   for name, published in entries}
    inputs = ("hatch_iga.py", "hatch_geometry.py", "fukuda_reference.py", "matched_search/adjoint_200mm.json")
    hashes = {name: sha256((args.hatch_root / name).read_bytes()).hexdigest() for name in inputs}
    for path, expected in anchor["hatch_response_solver_files_sha256"].items():
        if hashes[path] != expected:
            raise RuntimeError(f"Solver source differs from the matched search: {path}")
    record = {
        "response_order": RESPONSES, "design_coefficient_order": ["beta_x", "beta_y", "gamma_x", "gamma_y"],
        "complex_step": H_COMPLEX, "difference_steps": STEPS, "state_level": anchor["discretization_level"],
        "directional_coefficients": direction.tolist(), "source_sha256": hashes,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "centres": results,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(f"Verified projection ablations: {args.output}", flush=True)


if __name__ == "__main__":
    main()
