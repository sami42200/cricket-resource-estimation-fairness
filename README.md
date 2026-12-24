# Cricket Resource Estimation and Adjudication Fairness

**When better forecasts do not necessarily yield better decisions: an empirical study of gender-specific resource estimation in international ODI and T20 cricket.**

Research by Soumyadeep Roy · Computational replication materials · Manuscript in preparation (December 2026).

## Research question
Do gender-specific scoring levels and resource-curve shapes improve remaining-run forecasting, and do such changes improve simulated rain-interruption adjudication? This work distinguishes predictive performance from decision quality.

## Principal recorded findings

- 9,243 international matches: 8,150 historical and 1,093 temporally reserved; 979 independent forecasting matches and 914 independent decision matches.
- HARE compares H0 (shared scoring level and curve), H1 (gender-specific scoring levels with a shared curve), H2 (partially pooled group-specific curves), and H3 (separately estimated curves), against public Standard Edition and proportional baselines.
- Independent T20 gender-balanced RMSE: H1 **29.35163 runs**, H2 **29.48442**, public empirical baseline **31.44435**. H1 minus public empirical RMSE: −2.092719 runs (nominal 95% CI −2.854867 to −1.336217); H2 minus H1: +0.132785 runs (nominal 95% CI +0.036568 to +0.228896).
- Historical T20 all-checkpoint adjusted H2-vs-H1 gender interaction: +0.842419 percentage points (95% CI +0.349213 to +1.335625). Independent: +0.509182 pp (95% CI −0.070399 to +1.088764; p=0.084435; 763 matches). **The frozen primary replication criterion was not met.**
- Part 10A recorded 279/279 implemented internal consistency checks passed. This is not independent peer review or a fresh execution of the research.

The evidence does not establish superiority over the proprietary official professional DLS method or justify replacing existing rain rules.

## Repository map

| File | Purpose |
|---|---|
| [research_notebook.ipynb](research_notebook.ipynb) | Original uploaded notebook, with recorded outputs and plots |
| [research_notebook_source_only.ipynb](research_notebook_source_only.ipynb) | Output-cleared copy with identical cell sources |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Environment, data provenance, reproduction steps and limitations |
| [recorded_results.json](recorded_results.json) | Key recorded findings and frozen-protocol fingerprints |
| [independent_forecast_rmse.csv](independent_forecast_rmse.csv) | Recorded independent forecasting RMSE |
| [notebook_cell_manifest.json](notebook_cell_manifest.json) | Per-cell source hashes and output counts |
| [verify_snapshot.py](verify_snapshot.py) | File and notebook snapshot integrity checker |
| [SHA256SUMS.txt](SHA256SUMS.txt) | File-level SHA-256 manifest |
| [requirements.txt](requirements.txt) | Reference dependency list, not a fully locked environment |

## Verify and reproduce

```bash
git clone https://github.com/sami42200/cricket-resource-estimation-fairness.git
cd cricket-resource-estimation-fairness
python verify_snapshot.py
```

The notebook was executed on Kaggle with a GPU. Read the replication guide before rerunning. The original raw data ZIPs, generated frozen protocol directory and 116.7 MB replication archive were not supplied with the notebook, so an exact offline rerun cannot be guaranteed without those files. Live Cricsheet archives evolve. The integrity checker verifies repository artifacts, not underlying scientific validity.

## Data and references

- [Cricsheet ball-by-ball data](https://cricsheet.org/downloads/) and [JSON schema](https://cricsheet.org/format/json/).
- [ICC public Standard Edition](https://www.icc-cricket.com/news/duckworth-lewis-stern).
- [Prior JQAS study](https://doi.org/10.1515/jqas-2026-0086).
- Bhattacharya, Gill & Swartz (2011), [Duckworth–Lewis and Twenty20 cricket](https://doi.org/10.1057/jors.2010.175).
- McHale & Asif (2013), [A modified Duckworth–Lewis method](https://doi.org/10.1016/j.ejor.2012.09.036).
- Stern (2016), [The Duckworth–Lewis–Stern method](https://doi.org/10.1057/jors.2016.30).
- Aronow, Samii & Assenova (2015), [Cluster-robust variance estimation for dyadic data](https://doi.org/10.1093/pan/mpv018).

## Citation and limitations

When discussing this unpublished study, cite Soumyadeep Roy, *Cricket Resource Estimation and Adjudication Fairness* (research repository, 2026), with the specific Git commit accessed. This repository is not an assertion of article acceptance. Public data retain their source licenses; no broad new code license has been selected. Simulated adjudication uses completed-match outcomes as a proxy, not a unique definition of fairness. See the notebook and guide for all limitations.
