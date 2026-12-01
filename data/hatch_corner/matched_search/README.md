# Matched 200 mm hatch optimization

The two routes start at the same reference shape and use the same level 0 discretization, four design coefficients and constraints. Each JSON file records every equilibrium solve. Independent endpoint checks are counted separately. The original finite element geometries and stresses are in the parent hatch directory.

Run from a working copy with the dependencies listed in the parent directory.

    python -B matched_hatch.py adjoint --output adjoint_fresh.json
    python -B matched_hatch.py difference --output difference_fresh.json
