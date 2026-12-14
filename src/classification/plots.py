import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay


def save_variance(original, inputs, out):
    encoded = original[:-1].transform(inputs)
    variance = PCA(svd_solver="full").fit(encoded).explained_variance_ratio_
    variance_table = pd.DataFrame({"component": np.arange(1, len(variance) + 1),
                               "explained_variance": variance,
                               "cumulative_variance": np.cumsum(variance)})
    variance_table.to_csv(out / "pca_variance.csv", index=False)
    plt.plot(variance_table.component, variance_table.cumulative_variance)
    plt.axhline(0.9, color="red", linestyle="--")
    plt.xlabel("Components")
    plt.ylabel("Cumulative development variance")
    plt.tight_layout()
    plt.savefig(out / "pca_variance.png", dpi=140)
    plt.close()


def plot_confusion(row, name, configuration, out):
    matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    ConfusionMatrixDisplay(matrix, display_labels=["Not canceled", "Canceled"]).plot(cmap="Blues")
    plt.title(name + " " + configuration + " - historical holdout")
    plt.tight_layout()
    plt.savefig(out / (name + "_" + configuration + "_confusion.png"), dpi=140)
    plt.close()
