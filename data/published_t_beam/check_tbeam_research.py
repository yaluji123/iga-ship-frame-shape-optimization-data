"""Check measured flat T-beam symmetry, restart and offset comparisons.

Supply the new results JSON and the earlier symmetric benchmark comparison.
Optional solver logs enable a check of the recorded evidence hashes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check(data, old, log_dir=None):
    restart = data["negative_start"]
    prior = old["analytical"]
    require(restart["search_evaluations"] == len(restart["search"]) == prior["search_center_state_count"],
            "Different analytical center counts")
    require(restart["endpoint_evaluations"] == len(restart["independent_endpoint"]) == 3,
            "Incomplete fresh endpoint stencil")
    offsets = [abs(a["offset_m"] + b["web_offset_m"]) for a, b in zip(restart["search"], prior["optimizer_samples"], strict=True)]
    compliances = [abs(a["compliance_Nmm"] - b["compliance_nmm"]) for a, b in zip(restart["search"], prior["optimizer_samples"], strict=True)]
    require(max(offsets) < 1e-10 and max(compliances) < 1e-9, "Restart trajectory reflection failed")
    require(abs(restart["endpoint_m"]) < 1e-8, "Restart did not recover the centered web")
    cm, c0, cp = (q["compliance_Nmm"] for q in restart["independent_endpoint"])
    cs = restart["search"][0]["compliance_Nmm"]
    grad = (cp-cm)/(2*restart["endpoint_stencil_m"]*cs)
    require(abs(grad) < 1e-5 and abs(grad-restart["endpoint_normalized_centered_gradient_per_m"]) < 1e-15,
            "Endpoint finite difference mismatch")
    require(abs(c0/cs - restart["normalized_endpoint_compliance"]) < 1e-14,
            "Endpoint compliance mismatch")
    all_rows = [*restart["search"], *restart["independent_endpoint"]]
    profile_rows = []
    require([p["span_counts_web_flange"] for p in data["profiles"]] == [[2,1],[4,2]], "Unrecognized meshes")
    for p in data["profiles"]:
        require([q["offset_m"] for q in p["evaluations"]] == [0, -0.2, 0.2], "Unexpected offsets")
        z, m, s = [q["compliance_Nmm"] for q in p["evaluations"]]
        rise = 100*((m+s)/(2*z)-1)
        require(rise > 0 and min(m,s) > z and abs(m-s)/z < 1e-9, "Profile offset or symmetry mismatch")
        require(abs(rise - p["mean_compliance_rise_percent"]) < 1e-12, "Offset penalty mismatch")
        profile_rows.append(dict(spans=p["span_counts_web_flange"], centered_Nmm=z, minus_Nmm=m, plus_Nmm=s,
                                 mean_relative_rise_percent=rise))
        all_rows.extend(p["evaluations"])
    require(all(row["factorizations"] == 1 and abs(row["volume_m3"]-4) < 1e-10
                and row["relative_equilibrium_residual"] < 1e-10 for row in all_rows), "Equilibrium records do not conform")
    if log_dir:
        for r in all_rows:
            require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", r["label"]), "Invalid label")
            hash_ = hashlib.sha256((log_dir / (r["label"] + ".log")).read_bytes()).hexdigest()
            require(hash_ == r["log_sha256"], f'{r["label"]} log hash disagrees')
    return dict(
        restart_terminal_offset_m=restart["endpoint_m"],
        restart_normalized_compliance=c0/cs,
        endpoint_normalized_derivative_per_m=grad,
        max_reflection_position_defect_m=max(offsets),
        max_reflection_compliance_defect_Nmm=max(compliances),
        equilibrium_files=len(all_rows),
        profile=profile_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--log-dir", type=Path)
    opts = p.parse_args()
    out = check(json.loads(opts.new.read_bytes()), json.loads(opts.reference.read_bytes()), opts.log_dir)
    print(json.dumps(out, indent=2))
