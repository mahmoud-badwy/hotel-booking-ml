# End-to-End Application (Streamlit GUI)

Run the interactive dashboard and live booking predictor from the project root:

```powershell
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

Ensure saved regression inference artifacts exist before launching:

```powershell
.venv\Scripts\python.exe main.py evaluate --task regression
```