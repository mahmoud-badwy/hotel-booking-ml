# CSE382-Hotel-Booking-ML

See [BRANCHING.md](BRANCHING.md) for the team's model branch naming convention.

## Clustering baseline

The Milestone 1 City Hotel clustering baseline is integrated into the project CLI:

```powershell
python -m pip install -r requirements.txt
python main.py train --task clustering --model baseline
```

Put the original `H2.csv` in `data/raw/H2.csv` before running. The clustering input retains all 79,330 rows, including duplicate booking snapshots; supervised tasks continue to use their own shared split and duplicate-removal setting. The fixed K-Means baseline uses four clusters and the seed in `config.yaml`. Its settings are in `configs/clustering.yaml`.

Results and the generated report are in `outputs/clustering/`. The fitted pipeline and visualization PCA are saved in the ignored `artifacts/clustering/` folder. Clustering is descriptive and does not use cancellation or ADR as features.
