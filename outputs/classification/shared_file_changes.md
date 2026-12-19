# Shared file changes

- `main.py`: routed classification analyze, training, tuning, evaluation display, and prediction to the reworked classification modules. Regression and clustering branches were preserved.
- `app/streamlit_app.py`: replaced classification results display and added a P1-only input form in the existing Live Booking Predictor page. Regression and clustering forms remain in place.
- `requirements.txt`: raised the minimum Streamlit version to 1.68 for the existing GUI width option and headless testing.
