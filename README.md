# Additional analyses for cricket resource estimation

These materials extend the [original notebook](../research_notebook.ipynb) through Parts 11–15. The original primary replication criterion was not met. Subsequent comparisons are exploratory. The rolling evaluation overlaps the original later sample. Its observations should not be added to the original totals.

## Start here

| Question | Evidence |
|---|---|
| How sensitive are conclusions to policy weights, costs and forecast scale? | [11A](results/11A/tables), [11B](results/11B), [11C](results/11C/tables) |
| Where do simulated decisions change? | [Checkpoints](results/12A/checkpoints.csv), [paired timing](records/12B.txt), [match states](records/12C.txt) |
| What happens when training directly for decisions? | [Locked H4](results/13A/locked_later.csv), [paired tests](records/13B.txt), [blends](records/13C.txt), [objective controls](records/13D.txt) |
| Do the findings persist over time and across competitions? | [Rolling estimates](results/14A/rolling.csv), [matched 2026](results/14B/matched.csv), [franchise leagues](results/14B/league_transfer.csv) |
| Can recorded targets be reconstructed? | [Timing scenarios](results/15A), [external evidence](results/15B/README.md), [terminal comparisons](results/15C/terminal_matches.csv), [summary](results/15C/summary.csv) |

## Reading the results

H4 is a monotone decision-optimised rule penalised for departing from a public resource table. Negative H4 minus public loss favours H4. A changed checkpoint includes a change to or from a tie. Affected matches count each chase at most once. Loss is averaged over live checkpoints within a match. International comparisons balance the two competitions. The franchise headline gives each league equal weight.

* The locked model changed 157 checkpoint decisions in 124 of 763 later T20 international chases. Its loss difference was −0.162 points.
* Across five annual test cohorts, the rolling rule changed 567 checkpoint decisions in 460 of 3,565 chases. The pooled difference was −0.056 points (nominal 95% country-dyadic interval −0.204 to +0.093, conditional on fitted rules).
* In 473 franchise chases the locked model’s equal-league difference was +0.078 points (descriptive paired bootstrap interval −0.628 to +0.788).
* Eight report-supported terminal reconstructions agreed on the winning side despite an average absolute par difference of 7.75 runs. One of four additional inferred cases changed the winner under the stated assumptions. The study cannot establish official adjudication error or reproduce proprietary software.

## Provenance and limits

This is a partial research record. The [code directory](code) contains available analysis scripts, including a compact Part 15C implementation. These are working versions and may differ from the final Kaggle cells in formatting, diagnostics and exports. The original 11A source and full executed extension notebook are unavailable here. Part 11B uses recorded aggregates. Part 11C provides a bounds calculation. The complete 11A and 11C spreadsheet and plot exports are omitted in favour of CSV tables.

* 11A, 11C and 15A CSV and JSON files were taken from the original output archives. The 15A fields describing verification reflect the status before the 15B audit.
* 11B tables are local aggregate calculations. Part 15B includes the evidence mapping, source links and a replay script adapted to accept the extracted 15A directory.
* The 12A, 13A, 14A and 14B summary tables were transcribed at the displayed precision. The two 15C tables were parsed from the recorded console output. Files under records are selected console excerpts. These summaries do not contain the underlying fitted grids or all match-level predictions.
* The Kaggle scripts depend on frozen inputs and intermediate files, some referenced by their original archive names. The Part 12A state export, Part 13A locked model and state exports, annual models and predictions, and the original public resource array are among the inputs required for fuller reproduction. The public resource SHA-256 appears in [15A metadata](results/15A/manifest.json). The expected locked H4 SHA-256 is a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e.
* See the [original replication guide](../REPRODUCIBILITY.md) for environment and raw data limitations. Some code can retrieve live cricket archives, which change over time. Use frozen source versions for exact comparisons.

## Check this snapshot

From the repository root, run the following with Python 3.9 or newer. The extension check uses the standard library and does not train models.

    python extensions_11_15/verify_extensions.py

To reproduce the evidence joins from the included CSV files, use an empty output directory.

    python extensions_11_15/results/15B/replay.py extensions_11_15/results/15A replay_output

The checks cover file integrity and selected numerical identities. They do not independently validate the scientific conclusions. Keep the original root checksum file unchanged when adding this directory.
