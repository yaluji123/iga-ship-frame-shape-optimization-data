# Cantilever area limits

The three allowance records contain the optimization histories and independent endpoint checks. The response and profile files summarize the results for the same reference load and initial rectangle.

Run the archive check from this directory. The second command also repeats the independent finite element reassessment.

    python -B verify_area_tradeoff.py .
    python -B verify_area_tradeoff.py . --recompute-fe ..
