The case directories document model conditions and verification commands.

The verification datasets cover manufactured shell fields, the controlled T and L joints, and the moving open joints.
The single_edge_cantilever and published_t_beam directories provide the optimization benchmarks.
The area_tradeoff subdirectory gives the three cantilever allowances. The T-beam offset checks record the mirrored restart and the two grid comparisons.
The hatch_corner directory contains the deck and coaming shape designs, finite element inputs, registered profiles and the 90 mm fixed-distance replay.
See the READMEs in these directories for the new calculations. SHA256SUMS.txt validates every other file under data.

Check the added benchmark records from their respective case directories:

  cd single_edge_cantilever
  python -B area_tradeoff/verify_area_tradeoff.py area_tradeoff
  python -B area_tradeoff/verify_area_tradeoff.py area_tradeoff --recompute-fe .

  cd published_t_beam
  python -B check_tbeam_research.py offset_observations.json comparison_results.json

The first cantilever command checks the recorded optimization and endpoint evidence, and the optional command repeats the independent finite element reassessment. The T-beam checker validates the recorded equilibrium responses and comparison results. The original compiled shell solvers used for these benchmark searches are not distributed here.
