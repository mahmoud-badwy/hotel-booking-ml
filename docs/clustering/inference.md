# Assigning a new booking to a fitted clustering result

`src/clustering/inference.py` defines `NearestClusterAssigner` for the two algorithms without a native `predict` method. It applies the clustering-only `make_features` function and the fitted clustering preprocessor. It then finds the nearest fitted reference vector using Euclidean distance in that transformed feature space. It never reads cancellation, ADR, or other supervised outcomes.

For **agglomerative clustering**, the reference vectors are the 2,000 bookings used to fit the hierarchy, with their tuned labels. A new booking receives the label of its nearest sampled booking. This is a nearest-neighbor approximation to the existing partition, not a new hierarchical fit. The profile and size chart therefore describe the 2,000-row fit sample.

For **DBSCAN**, the reference vectors are the fitted core vectors and their cluster labels. A new booking receives the label of its closest core vector only if that vector is within the fitted `eps` radius; otherwise it receives `-1` (noise). This extends the fixed density result to a new booking. Adding that booking and refitting DBSCAN could change the density structure, so the GUI labels the method explicitly. DBSCAN profiles include noise and cover the full H2 cohort.

The training run saves `agglomerative_tuned_assigner.joblib` and `dbscan_tuned_assigner.joblib`. K-Means and Gaussian mixtures keep their native prediction pipelines. The GUI selects these four tuned families and uses the corresponding `outputs/clustering/<algorithm>/cluster_profiles.csv` for interpretation. Baseline K-Means and GMM artifacts remain available for comparison.
