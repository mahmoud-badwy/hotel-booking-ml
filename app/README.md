# End-to-End Application (Streamlit GUI)

Run the interactive dashboard and live booking predictor from the project root:

```powershell
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

Run the clustering training pipeline once to generate profiles and prediction artifacts for all four clustering algorithms:

```powershell
.venv\Scripts\python.exe main.py train --task clustering --model all --n-jobs 1
```

On the Clustering page, select an algorithm and baseline or tuned stage to inspect its comparison row, PCA view, size chart, and numeric/categorical profiles. The Live Booking Predictor supports native K-Means/GMM predictions and labeled fixed-model assignments for Agglomerative/DBSCAN at both stages. See [inference.md](../docs/clustering/inference.md) for the latter methods.

Ensure saved regression inference artifacts exist before launching:

```powershell
.venv\Scripts\python.exe main.py evaluate --task regression
```
