# Hatch sampling at a fixed distance of 90 mm

Supporting research data for Section 5.3.2 of *Stress-driven isogeometric shape optimization at shell connections in ship structures*.

This check uses ten existing shell finite element solutions. The five shapes at each mesh size use the geometry and shell meshes of the published replication dataset. Table 5 and Figure 7 use material-following deck stations. In this check the same 41 curve parameters define deck stations 90 mm along the normal into the deck from the current corner. The two deck-face von Mises values are averaged and interpolated using the deck triangles. The 82 published coaming-face values enter the KS aggregate with the 41 re-evaluated deck values. Each percent reduction uses the initial geometry on the same mesh.

The script uses the geometry, meshes and registered coaming stresses in the [parent hatch directory](../README.md).

## Files

- fixed_offset_results.csv reports ten results, peak stations and the SHA-256 of each published mesh. Stress and length units are MPa and mm. Stations are numbered from 1.
- deck_face_stresses.npz contains the nodal deck stresses extracted from the Abaqus/Standard 2024 solutions. For each case ID it stores three numeric arrays with the suffixes _node_labels, _face_MPa and _reaction_N. Each stress row contains the von Mises values on the two deck section faces. The labels use Abaqus numbering and match the labels in the mesh. Case IDs match the directories in finite_element.
- replay_90mm.py verifies the mesh hashes, deck node labels and reactions, and replays the original material-following deck sampling before evaluating the fixed-distance points. It reads the original coaming-face samples in the published results. It creates a fresh CSV that can be compared with fixed_offset_results.csv.

## Replay from the extracted fields

Use Python 3 with NumPy, SciPy and Matplotlib. Importing the published geometry module also uses Gmsh, meshio and scikit-fem. From this directory in a working copy of the dataset, run:

    python -B replay_90mm.py --hatch .. --output fixed_offset_replayed.csv

This route runs as Python postprocessing with the extracted stresses and the public data.

## Rebuild the nodal stresses from the published inputs

Copy each of the ten case.inp files to a working subdirectory named with the corresponding case ID. Run the solver there and use the public read_hatch_odb.py script in data/hatch_corner to extract nodal_stress.json. This route requires Abaqus/Standard.

    abaqus job=case input=case.inp interactive
    abaqus python path/to/dataset/data/hatch_corner/read_hatch_odb.py case.odb nodal_stress.json

After extracting all ten files, pass their common working directory to --fields. The script then uses the extracted JSON files for the deck stresses.

    python -B replay_90mm.py --hatch .. --fields path/to/working_cases --output fixed_offset_replayed.csv

## Reference results

For the two local reshaping cases with limits of 100 and 200 mm, the 90 mm sample gives KS reductions of 4.62% and 6.33% on the 16.25 mm mesh and 4.76% and 6.41% on the 32.5 mm mesh. The material-following reductions in Table 5 are 5.18% and 6.58% on the finer mesh, and 5.37% and 6.67% on the coarser mesh.

The hatch figure is Figure 7 in the accompanying manuscript. The profile data in the parent directory use the original figure number 13 in the file name.
