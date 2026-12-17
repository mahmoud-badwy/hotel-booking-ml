# `configs/clustering.yaml`

This YAML file defines only clustering experiment settings. `search_rows` fixes the common sample for parameter search, hierarchy fitting and final internal comparison. `silhouette_rows` is a reproducible subset of it to keep pairwise silhouette computation affordable. `dendrogram_rows` is smaller so the tree is readable. `k_values` is the explicit cluster-count grid; `min_cluster_percent` rejects tiny partitions when selecting a candidate. The random seed comes from the shared top-level `config.yaml` and is recorded in the run manifest.

Changing these values changes the experiment. Rerun `python main.py train --task clustering --model all` and keep the regenerated search table, comparison and report together.
