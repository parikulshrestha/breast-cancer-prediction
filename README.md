# Breast Cancer Prediction Project

A Flask application for exploring a saved classifier trained on the Wisconsin Breast Cancer Diagnostic dataset. It is a research prototype, not a clinical diagnostic tool, and must not be used for medical decisions.

## Run locally on Windows

From this project folder, start the app with the bundled Python environment:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5001`. The first visit lets you create a local account. Stop the server with `Ctrl+C`.

If the bundled environment is missing, create a new one and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## Included interfaces

- Sign in and account registration
- Workspace dashboard
- Prediction form with sample rows from the included dataset
- CSV batch predictions with downloadable input template and results
- Per-account prediction history with delete controls
- Downloadable PDF summaries for saved predictions
- Model and dataset analytics with evaluation charts
- Model and feature reference
- Profile and password settings

Accounts and prediction history are stored in the local SQLite database under `database/`. The saved model and its metadata are under `models/`; training, preprocessing, and evaluation scripts are under `src/`.

The `.env` file holds the local Flask secret key. Keep it private and do not include it in public project archives.


## Live Demo

[View Live Project](https://breast-cancer-prediction-3-n6wd.onrender.com)
