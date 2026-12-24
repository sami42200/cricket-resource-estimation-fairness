# Reproduction and verification guide

## 1. Inspect the recorded execution
Open `research_notebook.ipynb` locally in Jupyter or download it from GitHub. It preserves the original uploaded bytes, including all recorded outputs, figures and duplicated cells. GitHub's notebook renderer may have size limits; download the file if necessary. The output-cleared copy retains the exact sources.

Run `python verify_snapshot.py` from the repository root with Python 3. The script checks the published SHA-256 manifest, original notebook sources, and source-only copy. It does not execute the research or independently validate statistical claims.

## 2. Reproduce in Kaggle
The recorded environment was Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.1.3 and pandas 2.3.3, with CUDA 13.0 and Tesla T4 GPUs. The notebook uses Kaggle paths (`/kaggle/working/DLS_PAPER_2`), GPU-dependent routines, live IPython history, and cached raw archives. Use a fresh Kaggle notebook session with internet access, GPU acceleration and sufficient storage. Import the source-only notebook rather than a standalone script; execute the cells in their original order. Some cells are duplicated in the original; preserve the historical notebook structure for freeze/replay logic. Do not change the validation protocol or tune using holdout outcomes. Dependency versions not recorded here are not asserted to be locked. The requirements file is a reference list, not a tested standalone environment lock.

## 3. Source data and temporal split
- [Cricsheet downloads](https://cricsheet.org/downloads/): ODI (`odis_json.zip`) and T20 international (`t20s_json.zip`).
- [Cricsheet JSON schema](https://cricsheet.org/format/json/).
- [Cricsheet licensing information](https://cricsheet.org/article/licensing-and-venues-registry/).
- [ICC Standard Edition documentation](https://www.icc-cricket.com/news/duckworth-lewis-stern).

The historical cutoff was 2026-03-05; the reserved data began 2026-03-07. Historical training ran through 2022, validation used 2023, and historical testing started in 2024. The recorded corpus date range ended 2026-12-21. The notebook used cached match archives containing 3,289 ODI and 5,954 T20I files. Live downloads change; merely downloading today's files cannot guarantee identical results. For an exact replication, the original cached archives and the generated validation freeze must be retrieved from the author's original Kaggle run.

## 4. Expected outputs and interpretation
Use `recorded_results.json` and `independent_forecast_rmse.csv` to cross-check the recorded results, then compare the regenerated checksums, state counts, forecast errors, primary interaction and intervals. Part 9D's frozen primary criterion was NOT met. Part 10A reports 279 internally implemented checks passed; this is a consistency audit, not independent peer review.

Part 10B generated `PUBLICATION_PAPER_2_20261223_205936_525609.zip` (106 files) and `REPLICATION_PAPER_2_20261223_205936_525609.zip` (432 files), and a verification report. Those artifacts and original dataset ZIPs were not supplied with the notebook upload; they are not present in this repository. The code records the steps to generate them. An exact offline replay requires the additional archived inputs/outputs. No proprietary official DLS software is supplied or reconstructed.

## 5. Scope
The study simulates interruptions against outcomes of completed matches; this is a proxy for decision quality, not a uniquely established definition of fairness. Strategic adaptation, incomplete interruption histories, finite team networks, exploratory equivalence margins and nominal forecast intervals limit generalization. No claims of official adoption, accepted publication, or independent reproduction are made.
