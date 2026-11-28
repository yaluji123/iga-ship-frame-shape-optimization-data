"""Resolve the active curvature constraint of the 100 mm local design."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar, nnls

import hatch_geometry as geo
from hatch_iga import Analysis, MIN_FORCE_RATIO, geometry_jacobian, geometry_margins


def polish(seat_limit, trial, baseline):
    """Refine the terminal SLSQP iterate on its active geometric constraints."""
    upper=geo.ratio_bounds(seat_limit)[1]
    axis=[upper,upper]
    if not np.allclose(trial[:2],axis,atol=1e-10,rtol=0.):
        raise ValueError("This trial does not have both seating displacements active")
    q0=geo.fit_metrics(trial,seat_limit)["maximum_signed_curvature_at_q"]
    curvature_target=-1e-10
    q_window=(max(0.,q0-.025),min(1.,q0+.025))
    model=Analysis(0)
    states={}

    def turning(shape):
        return minimize_scalar(lambda q: -geo.signed_curvature(q,shape),bounds=q_window,method="bounded",
                               options={"xatol":1e-13})

    def tangent_slope(gx):
        gy=brentq(lambda gy: -turning([*axis,gx,gy]).fun-curvature_target,
                  trial[3]-.016,trial[3]+.016,xtol=1e-13)
        x=np.array([*axis,gx,gy])
        q_peak=turning(x).x
        h=1e-25
        dk=np.array([geo.signed_curvature(q_peak,x+d).imag/h for d in np.eye(4)[2:,:]*1j*h])
        state=model.solve(x)
        states[gx]=state
        g=np.array(state["ks_derivative_MPa"])[2:]
        slope=float(g[0]-g[1]*dk[0]/dk[1])
        print("active curvature",x.tolist(),state["ks_MPa"],"slope",slope,flush=True)
        return slope

    gx=brentq(tangent_slope,trial[2]-.002,trial[2]+.002,xtol=1e-9)
    opt=states[gx]
    x=np.asarray(opt["ratio"])
    physical=geo.fit_metrics(x,seat_limit)
    exact=turning(x).x
    spans=geo.rounded_spans()
    stations=np.unique(np.r_[np.concatenate([np.linspace(a,b,17) for a,b in zip(spans[:-1],spans[1:])])[1:-1],
                            exact,physical["maximum_signed_curvature_at_q"],physical["minimum_radius_at_q"]])
    area=geo.swept_corner_area([1.,1.])
    target=MIN_FORCE_RATIO*baseline["reaction_N"]
    bounds=np.asarray([geo.ratio_bounds(seat_limit)]*2+[(-geo.LOCAL_LIMIT,geo.LOCAL_LIMIT)]*2)
    margins=np.r_[x-bounds[:,0],bounds[:,1]-x,geometry_margins(x,stations,area,seat_limit),
                  opt["reaction_N"]/target-1]
    jac=np.vstack([np.eye(4),-np.eye(4),geometry_jacobian(x,stations,area,seat_limit),
                   np.asarray(opt["reaction_derivative_N"])/target])
    gradient=np.asarray(opt["ks_derivative_MPa"])/baseline["ks_MPa"]
    _,residual=nnls(jac[margins<5e-7].T,gradient)
    if residual>1e-6 or margins.min()<-1e-8 or physical["maximum_signed_curvature_per_mm"]>1e-9:
        raise ValueError(f"Polished endpoint failed stationarity or feasibility: {residual}, {margins.min()}")
    return {
        "initial_search_trial":trial, "selection":"stationary_root_on_active_seat_and_curvature_constraints",
        "seat_shift_limit_mm":seat_limit, "curvature_target_per_mm":curvature_target,
        "baseline":baseline, "optimized":opt,"optimized_geometry":physical,
        "minimum_constraint_margin":float(margins.min()), "kkt_residual":float(residual),
        "active_refinement_states":list(states.values()),
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("axis",type=Path)
    cli.add_argument("--trial",type=float,nargs=4,required=True)
    args=cli.parse_args()
    axis=json.loads(args.axis.read_text(encoding="utf-8"))
    data=polish(axis["seat_shift_limit_mm"],args.trial,axis["baseline"])
    args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("Independent stationarity",data["kkt_residual"],"minimum margin",data["minimum_constraint_margin"])
