"""Same-geometry, same-start search comparison for the coamed hatch.

The unchanged sibling hatch_iga module provides the governing equations.
Only the source of the two structural response gradients is switched.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import minimize, nnls

SOLVER_FILES = ("hatch_iga.py", "hatch_geometry.py", "fukuda_reference.py")
HERE = Path(__file__).resolve().parent
SOLVER_DIRECTORY = HERE if (HERE / SOLVER_FILES[0]).is_file() else HERE.parent
if not all((SOLVER_DIRECTORY / name).is_file() for name in SOLVER_FILES):
    raise FileNotFoundError("Place this script in the hatch data directory or one level below it.")
sys.path.insert(0, str(SOLVER_DIRECTORY))
from hatch_iga import Analysis, MIN_FORCE_RATIO, geometry, geometry_jacobian, geometry_margins

HEADLINE = ("ks_MPa", "reaction_N")
DIFFERENTIATED = ("ks_derivative_MPa", "reaction_derivative_N")
BASELINE = np.array([1.0, 1.0, 0.0, 0.0])
SEAT_LIMIT = 200.0
STEP = 1e-4
TOLERANCE = 1e-9
KKT_TOLERANCE = 1e-6


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class Search:
    def __init__(self, source):
        self.source = source
        self.physical = Analysis(0)
        self.states = {}
        self.hist = []
        self.derivatives = {}
        self.calls = {"center": 0, "probe": 0}
        self.checked_steps = []
        self.accepted = []
        self.low, self.high = np.array([(g, h) for g, h in self.bounds]).T
        self.initial_cut = geometry.swept_corner_area(BASELINE)
        spans = geometry.rounded_spans()
        initial_stations = np.unique(np.concatenate([np.linspace(a, b, 17)
                                                      for a, b in zip(spans[:-1], spans[1:])]))[1:-1]
        self.stations = np.unique(np.r_[initial_stations, np.linspace(0.48, 0.54, 241)])
        self.initial = self.center(BASELINE)
        self.scale = np.array([self.initial["ks_MPa"], MIN_FORCE_RATIO * self.initial["reaction_N"]])

    @property
    def bounds(self):
        lower, upper = geometry.ratio_bounds(SEAT_LIMIT)
        return [(lower, upper)] * 2 + [(-geometry.LOCAL_LIMIT, geometry.LOCAL_LIMIT)] * 2

    def state(self, x, role, grad=False):
        key = tuple(float(i) for i in x)
        if key in self.states:
            value = self.states[key]
            if grad and "ks_derivative_MPa" not in value:
                raise ValueError("An adjoint request cannot share a forward-only state")
            return value
        value = self.physical.solve(x, grad)
        self.calls[role] += 1
        self.states[key] = value
        self.hist.append({"x": value["ratio"], "role": role, "extra_adjoint": grad,
                          "ks_MPa": value["ks_MPa"], "reaction_N": value["reaction_N"],
                          "minimum_spectral_gap": value["calibration_spectral_gap"],
                          "relative_equilibrium_residual": value["relative_equilibrium_residual"]})
        if role == "center" and (self.calls["center"] - 1) % 5 == 0:
            print(self.source, self.calls, f'KS={value["ks_MPa"]:.9f}', flush=True)
        return value

    def center(self, x):
        return self.state(x, "center", self.source == "adjoint")

    def slopes(self, x):
        key = tuple(float(i) for i in x)
        if key in self.derivatives:
            return self.derivatives[key]
        if self.source == "adjoint":
            center = self.center(x)
            slope = np.array([center[n] for n in DIFFERENTIATED])
        else:
            slope = np.empty((2, 4))
            for i, delta in enumerate(np.eye(4) * STEP):
                left = self.state(x - delta, "probe")
                right = self.state(x + delta, "probe")
                slope[:, i] = [(right[n] - left[n]) / (2 * STEP) for n in HEADLINE]
        self.derivatives[key] = slope
        return slope

    def native_inputs(self, x):
        v = self.center(x)
        return np.array([v[n] for n in HEADLINE]) / self.scale

    def objective(self, x):
        return self.native_inputs(x)[0]

    def reaction_margin(self, x):
        return self.native_inputs(x)[1] - 1.0

    def margins(self, x):
        return geometry_margins(x, self.stations, self.initial_cut, SEAT_LIMIT)

    def margin_jac(self, x):
        return geometry_jacobian(x, self.stations, self.initial_cut, SEAT_LIMIT)

    def certify(self, result):
        x = result.x
        fit = geometry.fit_metrics(x, SEAT_LIMIT)
        if (fit["maximum_seating_line_shift_mm"] > SEAT_LIMIT + 1e-6 or
            fit["minimum_mid_surface_radius_mm"] < geometry.MIN_RADIUS - 1e-6 or
            fit["maximum_signed_curvature_per_mm"] > 1e-9 or
            fit["conservative_gap_to_cargo_mm"] < geometry.MIN_CARGO_GAP - 1e-7 or
            fit["minimum_deck_map_jacobian"] <= 0):
            raise ValueError(f"Independent continuous geometry check failed: {fit}")
        verification = Analysis(0)
        at_end = verification.solve(x, True)
        center = self.center(x)
        if not all(np.isclose(center[n], at_end[n], rtol=1e-12, atol=1e-10) for n in HEADLINE):
            raise ValueError("Independent endpoint differs from search response")
        slopes = self.derivatives.get(tuple(float(i) for i in x))
        adjoint = np.array([at_end[n] for n in DIFFERENTIATED])
        errors = None
        if slopes is not None:
            errors = np.linalg.norm(slopes - adjoint, axis=1) / np.maximum(np.linalg.norm(adjoint, axis=1), 1.0)
            if errors.max() > 1e-4:
                raise ValueError(f"Independent response-gradient check failed: {errors}")

        margins = np.r_[x - self.low, self.high - x, self.margins(x),
                         at_end["reaction_N"] / self.scale[1] - 1]
        gradients = np.vstack([np.eye(4), -np.eye(4), self.margin_jac(x), adjoint[1] / self.scale[1]])
        active = margins < 5e-7
        g = adjoint[0] / self.scale[0]
        _, kkt = nnls(gradients[active].T, g) if active.any() else ([], np.linalg.norm(g))
        if kkt > KKT_TOLERANCE or margins.min() < -1e-8:
            raise ValueError(f"Independent physical KKT check failed: {kkt}, {margins.min()}")
        return {"ratio": x.tolist(), **{key: at_end[key] for key in HEADLINE},
                "deck_peak_MPa": at_end["deck_peak_MPa"], "coaming_peak_MPa": at_end["coaming_peak_MPa"],
                "minimum_constraint_margin": float(margins.min()), "kkt_residual": float(kkt),
                "active_rows": np.flatnonzero(active).tolist(), "geometry": fit,
                "reaction_ratio_to_initial": at_end["reaction_N"] / self.initial["reaction_N"],
                "endpoint_source_gradient_error_relative": None if errors is None else dict(zip(HEADLINE, errors.tolist())),
                "independent_endpoint_solves": verification.calls}

    def optimize(self):
        constraints = [
            {"type": "ineq", "fun": self.reaction_margin, "jac": lambda x: self.slopes(x)[1] / self.scale[1]},
            {"type": "ineq", "fun": self.margins, "jac": self.margin_jac},
        ]
        solution = minimize(self.objective, BASELINE.copy(), jac=lambda x: self.slopes(x)[0] / self.scale[0],
                            bounds=self.bounds, method="SLSQP", constraints=constraints,
                            callback=lambda x: self.accepted.append(x.tolist()),
                            options={"maxiter": 48, "ftol": TOLERANCE})
        if not solution.success:
            raise ValueError(f"SLSQP failed: {solution.message}")
        before_check = self.physical.calls
        certified = self.certify(solution)
        if self.physical.calls != before_check:
            raise ValueError("Independent endpoint check unexpectedly added search evaluations")
        if sum(self.calls.values()) != self.physical.calls:
            raise ValueError("State count does not close")
        return {"scheme": self.source, "search_states": self.calls, "search_equilibrium_solves": self.physical.calls,
                "slsqp_major_iterations": int(solution.nit), "slsqp_reported_function_evaluations": int(solution.nfev),
                "starting_state": {k: self.initial[k] for k in ("ratio", "ks_MPa", "reaction_N", "free_dofs")},
                "verified_endpoint": certified, "accepted_iterate_trace": self.accepted,
                "physical_search_evaluation_history": self.hist}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheme", choices=("adjoint", "difference"))
    parser.add_argument("--output", type=Path, required=True, help="Write the new result to a working directory")
    args = parser.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    procedure = {
        "hatch_response_solver_files_sha256": {
            name: sha256((SOLVER_DIRECTORY / name).read_bytes()).hexdigest()
            for name in SOLVER_FILES
        },
        "seat_shift_limit_mm": SEAT_LIMIT, "discretization_level": 0, "design_family": "local",
        "relative_reaction_limit": MIN_FORCE_RATIO, "initial_design_coefficients": BASELINE.tolist(),
        "step_for_centered_structural_response_difference": STEP, "SLSQP_ftol": TOLERANCE,
        "base_constraint_stations_per_rounded_segment": 17,
        "common_curvature_refinement_q": [0.48, 0.54, 241], "independent_KKT_tolerance": KKT_TOLERANCE,
        "counts_scope": "Every actual full equilibrium solve in the search is counted, including the initial state, line search trials, and finite-difference probes. Each arm independently reassembles its endpoint with an adjoint for verification; that extra state is reported separately.",
    }
    start = time.monotonic()
    result = Search(args.scheme).optimize()
    print({k:v for k,v in result.items() if k not in ("physical_search_evaluation_history", "accepted_iterate_trace")}, flush=True)
    write(out, {**procedure, **result})
    print(f"Elapsed from script start: {time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
