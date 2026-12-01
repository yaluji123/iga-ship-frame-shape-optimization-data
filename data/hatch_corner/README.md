# Hatch corner and continuous coaming

The hatch sector extends the rectangular deck problem of Fukuda with a continuous vertical coaming. The circular coaming problem of Ohta separately checks load transfer. [Fukuda (1985)](https://doi.org/10.14856/wjsna.69.0_199) · [Ohta (1938)](https://doi.org/10.2534/jjasnaoe1903.1938.63_15)

The two plan shift allowances of 100 and 200 mm define numerical design domains. Cover and coaming are assumed to follow the same curve. The prescribed clearance and radius bounds are listed in the manuscript. A ship-specific cover arrangement is governed by its supports, seals and securing details. [IACS Recommendation No. 14 as reproduced by the Maritime and Coastguard Agency, pp. 57–60](https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/1152295/MSIS41_International_Load_Line_R05.23.pdf)

## Table 5 and the hatch stress profiles

- table11_responses.csv gives the ten path response rows and their input SHA-256 hashes. The reported element size is the corner mesh target. Peak station indices start at one.
- figure13_stress_profiles.csv gives all 410 station records, each with the deck stress, both coaming face stresses and the larger face value plotted in the coaming panel of manuscript Figure 7. The figure uses lines for the 16.25 mm data. It plots every fifth station and the relevant peak from the 32.5 mm data using open symbols.
- hatch_corner_results.json gives refined IGA responses, shape parameters, geometry and forming measures, optimization records and the same finite element samples. At each mesh and shape, the KS uses all 123 values in deck, first coaming face and second coaming face order. Its parameter is 0.5 per MPa.
- The five geometry identifiers are initial, axis_100, local_100, axis_200 and local_200. Each mesh folder contains the exact Abaqus input, matching sampling mesh, shape metadata and registered results. Units are mm, N and MPa, except where explicitly indicated.

## Fixed-distance sampling at 90 mm

The [fixed-distance check](fixed_distance_90mm/README.md) uses the same ten finite element solutions. The linked directory contains the extracted deck fields, replay script and results.

## Reanalysis in a working copy

The independent shell cases used Abaqus/Standard 2024. The meshing, projected shell analysis and stress registration use Gmsh, NumPy, SciPy, scikit-fem, meshio and Matplotlib. From a copy of a single finite_element subfolder, run:

    abaqus job=case input=case.inp interactive
    abaqus python ../../read_hatch_odb.py case.odb nodal_stress.json
    python ../../hatch_abaqus.py . --register

The 100 mm axis design and the local active constraint refinement can be repeated with:

    python hatch_iga.py axis_100.json --level 0 --family axis --seat-shift-limit 100 --objective-tolerance 1e-8
    python polish_tight_corner.py local_100.json axis_100.json --trial 1.0793021411578101 1.0793021411578101 -0.087155456372865661 -0.07867191029727115

For a fixed shape, use hatch_iga.py with --level 2 --evaluate followed by the stored shape coefficients. For the 200 mm searches, use --level 0 and --family axis or --family local. The forming data include geometric bend strain based on a neutral midsurface. Steel grade, equipment setup and springback depend on the fabrication procedure.

The [repository index](../../README.md) links to the shell verification and design benchmark evidence in this dataset. The historical rights notice and release terms are in [LICENSE](../../LICENSE).

The exponential sum in the aggregate stress can be partitioned into deck and coaming terms with `python -B analyze_stress_groups.py . stress_group_check.json`. The [matched search](matched_search/README.md) gives the independent state counts on the common level 0 model.


## Junction stresses and projection derivatives

The [junction and projection directory](junction_and_projection/README.md) provides the data for the two nodal peak columns of Table 5, Fig. 7(e,f), and the gradient comparison of Section 5.3.3.
