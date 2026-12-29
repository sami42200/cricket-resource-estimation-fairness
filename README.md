# Cricket Resource Estimation and Adjudication Fairness

**Soumyadeep Roy · International ODI and T20 cricket · Research materials for Parts 1–16E**

Do better forecasts of remaining runs lead to better decisions when rain ends a chase? This repository compares batting resource models in women’s and men’s cricket, then examines how often changing a rule changes the result assigned at a simulated interruption.

**Original comparison.** In the later international T20 sample, partially pooled curves reduced first-innings forecast error by 1.96 runs relative to the empirically scaled public table, yet increased decision loss by 1.99 points. In a separate rolling analysis, a rule trained directly on decision loss changed at least one simulated decision in 460 of 3,565 chases (12.9%). The average improvement was 0.056 loss points, with an interval spanning zero.

[Original notebook](research_notebook.ipynb) · [Source-only notebook](research_notebook_source_only.ipynb) · [Reproduction guide](REPRODUCIBILITY.md) · [Extension code](code/) · [Recorded output](records/) · [Results](results/) · [Checksums](SHA256SUMS.txt)

**Matched comparison (Parts 16D–16E).** At 3,807 paired checkpoints in 763 T20 matches, H2 reduced forecast RMSE by 1.23 runs relative to a public benchmark scaled to each competition. Simulated decision loss increased by 2.00 points. At equal wicket counts the forecast gain was uncertain. These analyses followed the original replication test and are exploratory.

[Part 16 tables](results/16/) · [Rebuild and check tables](verify_part16.py) · [Figure code and inputs](figures/)

## Study design

The original inventory contains 9,243 international matches across ODI and T20 formats. Of these, 8,150 were historical and 1,093 were reserved for later evaluation. The historical period ended on 5 March 2026. The later sample spans 7 March to 21 December 2026.

| Evaluation | Eligible observations | Question |
|---|---:|---|
| Later first innings | 979 matches, including 811 T20s | How accurately do models forecast remaining runs? |
| Later completed chases | 914 matches, including 763 T20s | How closely do simulated decisions agree with completed outcomes? |
| Rolling international T20 evaluation, 2022–2026 | 3,565 chases | How stable is the annually updated rule? |
| Franchise transfer, BBL, IPL, WBBL and WPL | 473 chases | How does the locked international rule perform in other competitions? |
| Later interruption audit | 45 flagged records, 22 eligible for scenario analysis | Which interruptions can be reconstructed from available evidence? |

These samples overlap. A match can contribute to both forecast and decision analyses, and the rolling evaluation includes the later international T20 chases. The original replication test used a frozen internal protocol. The additional analyses in Parts 11–16E are exploratory.

## How to read the comparisons

The public benchmark uses the published Standard Edition resource table. A proportional rule uses the fraction of deliveries consumed. H0 pools scoring levels and resource curves. H1 allows different scoring levels with a shared curve. H2 partially pools competition-specific curves. H3 estimates separate curves. H4 fits monotone thresholds to decision loss and penalises departures from the public benchmark.

For international T20 chases, the analysis simulates permanent stops after 5, 8, 10, 12, 15 and 18 overs while the chase remains live. An outright disagreement with the completed result costs 100 points and a tie discrepancy costs 50. The analysis averages eligible stops within each match, then gives women’s and men’s competitions equal weight in balanced international estimates.

A **switch** is a difference between two rules at one checkpoint, including a change to or from a tie. An **affected match** contains at least one switch. Several switches can occur in the same match. A negative H4 minus public loss difference favours H4.

## Results

### Original evaluation

The frozen primary replication criterion **was not met**. For H2 versus H1, the adjusted women-minus-men difference in the change in T20 decision loss was +0.842 points historically (95% CI +0.349 to +1.336). In the 763 later chases it was +0.509 points (95% CI −0.070 to +1.089, p = 0.0844). See the [recorded estimates and protocol fingerprints](recorded_results.json).

| Later T20 model | Remaining-run RMSE, runs | Decision loss, points |
|---|---:|---:|
| Public table with empirical forecast scale | 31.44 | 12.37 |
| Shared curve, H1 | 29.35 | 14.33 |
| Partially pooled curves, H2 | 29.48 | 14.37 |

Lower values are better in both columns. Contrasts use the underlying estimates before rounding. See the [forecast table](independent_forecast_rmse.csv) and [decision aggregates](results/11A/data/verified_part_9C_aggregates.csv).

### Decision optimisation and transfer

| H4 comparison | Chases | Affected matches | Switches | Loss difference | 95% interval |
|---|---:|---:|---:|---:|---:|
| [Locked rule, later internationals](results/13A/locked_later.csv) | 763 | 124 | 157 | −0.162 | −0.628 to +0.304 |
| [Annually updated rule, rolling evaluation](results/14A/rolling.csv) | 3,565 | 460 | 567 | −0.056 | −0.204 to +0.093 |
| [Locked rule, franchise transfer](results/14B/league_transfer.csv) | 473 | 110 | 138 | +0.078 | −0.628 to +0.788 |

The international intervals account for countries shared across matches and are conditional on the fitted rules. The franchise interval uses paired match resampling within leagues and weights the four leagues equally. The [matched 2026 comparison](results/14B/matched.csv) separates changes in the sample from changes in the fitted rule.

### Actual interruptions

Among the 22 scenario cases, 12 appeared to end at the stoppage, six had a candidate break for a single reduction, three had multiple interruptions and one had a shortened first innings. For the eight report-supported terminal cases, the mean absolute difference between reconstructed and recorded par was 7.75 runs. All eight assigned winners agreed. One of four additional cases inferred from commentary produced a possible reversal under the reconstruction assumptions. See the [source register](results/15B/audit_22.csv), [evidence notes](results/15B/README.md) and [terminal results](results/15C/summary.csv).

### Linking forecasts to decisions

Part 16A recorded 310 H2 switches relative to the public rule in 188 matches. Of these, 108 reduced loss, 199 increased loss and three left loss unchanged. The score was within five runs of public par at 273 switches. The probability benchmarks agreed on a favoured side at 267 switches. Of 189 changes away from the side favoured by both, 135 increased observed loss. These are checkpoint counts, so multiple observations can come from one match.

| H2 compared with the public table | All 3,807 pairs | Equal wickets, 669 pairs in 376 matches |
|---|---:|---:|
| Forecast gain at competition-specific scoring levels, runs | 1.230 [0.613, 1.848] | 0.018 [−0.678, 0.714] |
| Excess observed loss, points | 1.997 [0.973, 3.021] | 1.591 [−1.456, 4.638] |
| Excess model-implied regret, points | 1.515 [1.079, 1.952] | 2.390 [1.013, 3.767] |

Intervals are nominal 95% country-dyadic intervals conditional on fitted models. Gain subtracts H2 RMSE from public RMSE. Excess loss and regret subtract the public estimate from H2. Three of 3,810 chase checkpoints lacked a first-innings counterpart. The earlier comparison using 811 first innings, a pooled public scoring level and all 3,810 chase checkpoints answers a different question.

Matching equal wicket counts within a match selects a subset. Standardising the two innings to a common distribution of overs and wickets permits different matches to contribute to each state. All 48 related specifications yielded positive matched-scale forecast gains and positive excess loss. Their ranges are descriptive. Calibration was weaker near public par, and both probability models used the same training records. Model-implied regret is conditional on estimated outcomes and cannot establish fairness.

## Guide to Parts 1–16E

Parts 1–10 are in the [executed notebook](research_notebook.ipynb). The [cell manifest](notebook_cell_manifest.json) records the original cell order, source hashes and output counts. Parts 11–16E use the root-level code, records and results directories.

| Part | Contents | Where to look |
|---|---|---|
| 1–3 | Environment, match acquisition, delivery processing and checkpoint construction | [Notebook source](research_notebook_source_only.ipynb) |
| 4–5 | Public resources, forecast benchmarks, constrained curve estimation and evaluation | [Notebook](research_notebook.ipynb) |
| 6–8 | Simulated decisions, historical interruptions, team strength, time and country dependence | [Notebook](research_notebook.ipynb) |
| 9 | Protocol freeze, later cohort construction, replication and forecast evaluation | [Estimates](recorded_results.json) and [forecast errors](independent_forecast_rmse.csv) |
| 10 | Statistical consistency checks and original replication package | [Guide](REPRODUCIBILITY.md) and [snapshot verifier](verify_snapshot.py) |
| 11 | Policy weights, costs, decision changes and forecast decomposition | [11A tables](results/11A/tables/), [11B match summary](results/11B/match_summary.csv), [11C bounds](results/11C/tables/) |
| 12 | Checkpoint comparisons, paired timing and match-state analyses | [12A](results/12A/checkpoints.csv), [12B](records/12B.txt), [12C](records/12C.txt) |
| 13 | H4 fitting, paired evaluation, blended controls and alternative objectives | [13A](code/Part_13A.py), [13B](records/13B.txt), [13C](records/13C.txt), [13D](records/13D.txt) |
| 14 | Rolling validation and franchise transfer | [14A](results/14A/rolling.csv), [14B](results/14B/league_transfer.csv) |
| 15 | Conditional targets, source audit and terminal reconstruction | [15A](results/15A/), [15B](results/15B/), [15C](results/15C/) |
| 16A | Distance from par, changed decisions and affected matches | [Run log](records/16A.txt), [switches](results/16/16A_switches.csv), [available script](code/Part_16A.py) |
| 16B | Conditional win probabilities and calibration | [Run log](records/16B.txt), [metrics](results/16/16B_probability_performance.csv) |
| 16C | Expected regret, paired contrasts and probability perturbations | [Run log](records/16C.txt), [contrasts](results/16/16C_later_contrasts.csv) |
| 16D | Linked innings and scoring-level decomposition | [Run log](records/16D.txt), [paired estimates](results/16/16D_matched.csv) |
| 16E | Wicket restrictions, standardisation, team dependence and direction of switches | [Run log](records/16E.txt), [dyadic estimates](results/16/16E_full_dyadic.csv), [wicket sensitivity](results/16/16E_H2_restrictions.csv) |

## Verify the repository

Use Python 3.9 or newer. The three checks below use the standard library. The clone command preserves the line endings stored on GitHub, which matter for byte-level checksums.

```bash
git -c core.autocrlf=false clone https://github.com/sami42200/cricket-resource-estimation-fairness.git
cd cricket-resource-estimation-fairness
python -X utf8 verify_snapshot.py
python -X utf8 verify_extensions.py
python -X utf8 verify_part16.py
```

The UTF-8 flag ensures the notebook is decoded consistently on Windows and other platforms. The first two scripts read the same [SHA-256 manifest](SHA256SUMS.txt). It covers the original and extension files, including this README, and excludes itself. The first script also compares notebook sources and recorded output counts. The second checks selected cohort totals, terminal match identifiers, par differences and the recorded decision switch. The third script checks 26 CSV extracts against the printed logs, reconciles cohort and switch counts, and checks figure values against Parts 14 and 16. These checks do not train models or execute the notebook.

To export the printed Part 16 tables again, supply a new directory. The figure script uses the displayed aggregate values and generates three vector PDFs, 1,200 dpi TIFFs and copies of the plotting CSVs beside the script. Use a separate copy as shown to preserve the snapshot. Plotting requires Matplotlib and Pillow. Progress bars use tqdm when available.

```bash
python -X utf8 verify_part16.py --export extracted16
python -c "import shutil; shutil.copy('figures/make_figures.py','extracted16/')"
python extracted16/make_figures.py
```

To replay the Part 15B evidence joins from the included Part 15A tables, run this command from the repository root with a fresh output directory.

```bash
python results/15B/replay.py results/15A replay_output
```

The replay uses the curated evidence mapping. It does not retrieve or independently recheck match reports.

## Reproducibility and limitations

- The [Part 16 tables](results/16/) are extracts of console output at printed precision. The logs preserve the Kaggle paths for provenance. Paths in a log do not imply that those files are included. The available Part 16A script is a working version. The executed 16B–16E cells, fitted probability models, full checkpoint predictions, audits and bootstrap draws are not included. The table extraction script reproduces the printed summaries only.
- AI assistance included coding, documentation and plotting. The charts use numerical summaries from the recorded analyses.

- The [reproduction guide](REPRODUCIBILITY.md) describes the original Kaggle environment, data split and frozen protocol. The [requirements file](requirements.txt) lists reference dependencies. The original Part 10 audit recorded 279 passed internal checks.
- Parts 11A, 11C and 15A include CSV and JSON exports from the original analysis archives. Part 11B uses recorded aggregates. Part 15B includes a curated evidence register and a replay script.
- The 12A, 13A, 14A and 14B summaries were transcribed at the displayed precision. Part 15C tables were parsed from recorded console output. The records directory contains selected excerpts. The available scripts can differ from the final Kaggle cells in diagnostics, formatting and exported files.
- A full offline rerun requires additional files. These include the frozen raw archives, original Part 11A source, full executed extension notebook, Part 12A states, locked H4 model and state exports, annual grids and predictions, and frozen public resource array. The [Part 15A manifest](results/15A/manifest.json) records resource fingerprints. Live Cricsheet downloads can change.
- Completed outcomes serve as retrospective benchmarks. The data cannot establish how a genuinely interrupted match would have finished. Terminal reconstruction assumes full original allocations and no earlier resource loss. The public implementation cannot establish an error in proprietary professional DLS calculations or determine sporting fairness on its own.

## Data, references and citation

- [Cricsheet downloads](https://cricsheet.org/downloads/), [JSON specification](https://cricsheet.org/format/json/) and [licensing information](https://cricsheet.org/article/licensing-and-venues-registry/)
- [ICC Standard Edition documentation](https://www.icc-cricket.com/news/duckworth-lewis-stern)
- [Previous calibration and fairness study](https://doi.org/10.1515/jqas-2026-0086)
- [Bhattacharya, Gill and Swartz on T20 resources](https://doi.org/10.1057/jors.2010.175), [McHale and Asif on modified resource estimation](https://doi.org/10.1016/j.ejor.2012.09.036) and [Stern on DLS](https://doi.org/10.1057/jors.2016.30)
- [Aronow, Samii and Assenova on dyadic inference](https://doi.org/10.1093/pan/mxv018)

Suggested citation — Soumyadeep Roy (2026). *Cricket Resource Estimation and Adjudication Fairness*. [Research repository](https://github.com/sami42200/cricket-resource-estimation-fairness). Include the commit identifier used in your analysis.

Third-party data retain their source licences. No general code licence is specified in this snapshot.
