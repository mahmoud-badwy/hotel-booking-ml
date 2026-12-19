# Assigning a new booking to a fitted clustering result

`src/clustering/inference.py` defines `NearestClusterAssigner` for the two algorithms without a native `predict` method. It applies the clustering-only `make_features` function and the fitted clustering preprocessor. It then finds the nearest fitted reference vector using Euclidean distance in that transformed feature space. It never reads cancellation, ADR, or other supervised outcomes.

For **agglomerative clustering**, the reference vectors are the 2,000 bookings used to fit the hierarchy, with their tuned labels. A new booking receives the label of its nearest sampled booking. This is a nearest-neighbor approximation to the existing partition, not a new hierarchical fit. The profile and size chart therefore describe the 2,000-row fit sample.

For **DBSCAN**, the reference vectors are the fitted core vectors and their cluster labels. A new booking receives the label of its closest core vector only if that vector is within the fitted `eps` radius; otherwise it receives `-1` (noise). This extends the fixed density result to a new booking. Adding that booking and refitting DBSCAN could change the density structure, so the GUI labels the method explicitly. DBSCAN profiles include noise and cover the full H2 cohort.

The training run saves baseline and tuned assigners for agglomerative clustering and DBSCAN. K-Means and Gaussian mixtures keep their baseline and tuned native prediction pipelines. The GUI exposes both stages for all four algorithms and uses the matching profiles for interpretation. The DBSCAN baseline has many small groups under its untuned settings, so its output is primarily an experiment comparison rather than a recommended segmentation.
