# Shared file changes

- `main.py`: routed classification analyze, training, tuning, evaluation display, and prediction to the reworked classification modules. Regression and clustering branches were preserved.
- `app/streamlit_app.py`: replaced classification results display and added a P1-only input form in the existing Live Booking Predictor page. Regression and clustering forms remain in place.
- `requirements.txt`: raised the minimum Streamlit version to 1.68 for the existing GUI width option and headless testing.
- `data/raw/H2.csv` and `materials/project_description.pdf`: removed from Git tracking for the source ZIP, while leaving the local copies in place. H2 is obtained using the README link.
- `app/streamlit_app.py`: changed only classification bindings in the shared EDA and artifact panels to the current rework outputs and metadata. Regression and clustering branches were not edited.
