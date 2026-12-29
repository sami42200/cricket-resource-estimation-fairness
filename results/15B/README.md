# Part 15B | What can the match reports establish?

The 45 flagged records include 23 original exclusions and 22 cases screened for conditional targets. The audit preserves the exclusions. The original ZIP has SHA-256 845f26a9e411d6891e512457865b14bee75dd8f8bda6cc3659b421dfde985268.

## Results

| Evidence | Matches | Treatment |
|---|---:|---|
| Play ended at the stop, supported by reports or combined sources | 8 | Compare final score to par |
| Likely terminal, inferred from commentary sequence | 4 | Keep separate in sensitivity analysis |
| Break during chase with a matching recorded state | 5 | Conditional single-cut calculation |
| Break between innings | 1 | Conditional pre-chase calculation |
| Multiple disruptions | 3 | Recover allocation changes before reconstruction |
| First innings already shortened | 1 | Exclude from full-length first-innings scenario |

For the 12 terminal classifications, the final score minus the signed chasing margin equals the stored threshold minus one in 12/12. This is an arithmetic consistency check. It cannot verify the resource formula or establish when the threshold was announced. The source register flags conflicting reports and indirect classifications. A final threshold above or below the score alone never determines timing.

The uncertainty in Part 15A is about which event generated the target. Searching every candidate gave at least one exact match in 17/22 cases. In the six cases with one usable stop identified, five had an exact match somewhere, but zero matched at the selected event. The public calculation at those events fell 2 to 12 runs below the recorded target. Mean absolute gap was 5.83 runs overall, 8.33 in the three ODIs and 3.33 in the three T20s. All six are men's games. Both women's games in the screened set were terminal. No sex comparison follows from these gaps.

These six comparisons assume a single reduction from the standard initial allocation. One located break does not establish that assumption. Treat them as exploratory cases. The strongest timing evidence comes from Bangladesh chasing Pakistan, UAE chasing Nepal and Nepal chasing Scotland. The five-over Turkey chase relies partly on a live snapshot. The interval and Turkey-Israel cases also need confirmation of the full allocation sequence. Results are conditional differences between an existing public implementation and recorded thresholds. They do not establish official DLS error, fairness, or predictive superiority.

## Reproduction and evidence

Each audit row links its supporting reports or commentary. Some evidence comes from indexed excerpts and live feeds that can change. URLs may share a data provider. The closest event by target value was never used to select a break. Match IDs, legal balls, score and wickets must jointly identify one saved event. Overs use cricket notation, so 6.3 means 39 legal balls. Located events includes five partial observations across the three multiple-stop games. Only the six single-cut candidates enter conditional_6.csv. Terminal scores are in audit_22.csv.

Run the following with Python 3.9 or newer from the extracted folder. Keep evidence.json beside replay.py. The script reads the adjacent 15A folder or the original archive, uses the curated evidence mapping and rebuilds four CSV files. It does not fetch sources, refit models or independently validate the public table.

    python replay.py ../15A results

## Recommendation for the manuscript

Use this audit as a limitation and a worked example of why final scorecards cannot always identify the timing of a reduction. Keep actual-match reconstruction separate from the completed-chase experiments. For a stronger follow-up, obtain the allocation before and after each break, including any first-innings cuts, then independently adjudicate disputed rows and calculate public par at terminal states. Keep a separate result for the eight better-documented endings. For each multiple-stop case, record any stops that cost zero overs. No official worksheet was available in the submitted archive.
