# Clustering implementation guide

This folder documents the standalone City Hotel clustering workflow. It uses Python modules and the existing project CLI; no notebook is required. The measured, generated report is at `outputs/clustering/CLUSTERING_REPORT.md` after running the command below.

```powershell
python -m pip install -r requirements.txt
python main.py train --task clustering --model all --n-jobs 1
python -m unittest discover -s tests -p test_clustering.py -v
```

Put the original City Hotel `H2.csv` at `data/raw/H2.csv`. The run uses only that file and `configs/clustering.yaml`. It does not read the regression/classification dev/test split or any supervised labels. It writes clustering tables and figures to `outputs/clustering/` and fitted objects to ignored `artifacts/clustering/`.

## Why this design

The [CSE382 specification](../../materials/project_description.pdf) requires at least three clustering algorithms, each before and after parameter optimization, internal criteria, PCA visualization, a practical hierarchical sample/dendrogram, leakage review, and reproducibility. We implement K-Means, agglomerative clustering, Gaussian mixtures, and DBSCAN using a common sampled search cohort and fixed seed. The measured comparison reports fit sizes and noise shares explicitly.

LDA is a supervised transform: it requires class labels. The specification assigns the original/PCA/LDA comparison to classification. Applying cancellation labels inside clustering would violate its unsupervised requirement. See the generated report for a fuller explanation and references.

## Source files

| File | Documentation | Responsibility |
| --- | --- | --- |
| `src/clustering/data.py` | [data.md](data.md) | Strict H2 loading, allowlisted features, data audit |
| `src/clustering/preprocessing.py` | [preprocessing.md](preprocessing.md) | Numeric and categorical transformations |
| `src/clustering/experiments.py` | [experiments.md](experiments.md) | Clustering algorithms, search grids, internal scores |
| `src/clustering/inference.py` | [inference.md](inference.md) | Explicit new-booking assignment for agglomerative and DBSCAN |
| `src/clustering/plots.py` | [plots.md](plots.md) | EDA, search, PCA and hierarchy figures |
| `src/clustering/report.py` | [report.md](report.md) | Report generated from actual measured outputs |
| `src/clustering/train.py` | [train.md](train.md) | End-to-end run, saved tables and artifacts |
| `configs/clustering.yaml` | [config.md](config.md) | Experiment sample sizes and search space |
| `tests/test_clustering.py` | [tests.md](tests.md) | Leakage, preprocessing and algorithm checks |

## Output files

`data_audit.csv`, `numeric_summary.csv`, `input_outlier_summary.csv`, `data_quality.json` and `feature_distributions.png` describe the input. `search_sample_rows.csv`, `search_results.csv` and `search_silhouette.png` make tuning traceable. `comparison.csv` contains the eight baseline/tuned final comparisons. `selected_model.json` and the top-level assignment/profile files describe the chosen segmentation. Each algorithm has tuned files in `<algorithm>/` and baseline files in `<algorithm>/baseline/`, containing assignments, profiles, a cluster-size figure, and a PCA view; DBSCAN includes rows labeled as noise. `pca_explained_variance.png` and `hierarchical_dendrogram.png` are shared visual diagnostics. `run_manifest.json` records versions, features, configuration and input checksum. `CLUSTERING_REPORT.md` ties all results together.

The project-wide Streamlit app shows the comparison for all four algorithms and lets users inspect both stages of each model. K-Means and GMM use native prediction. Agglomerative and DBSCAN use the documented fixed-model assignment rules in [inference.md](inference.md). The existing CLI entry point calls `src.clustering.train.run`.
