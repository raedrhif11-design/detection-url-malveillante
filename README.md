# Malicious URL Detection

Detects phishing URLs from their text alone, with an XGBoost model served by a FastAPI API and a Streamlit interface.

## Results

Test set: 20% of about 20,000 URLs (half phishing, half legitimate).

| Input given to the model | Accuracy | F1 | ROC-AUC | False positives | Missed phishing |
|---|---|---|---|---|---|
| Full URL | 1.000 | 1.000 | 1.000 | 0.00% | 0.05% |
| **Host name only** | **0.833** | **0.819** | **0.899** | **9.15%** | **24.35%** |

**The near-perfect score is misleading.** The legitimate URLs are all home pages (`https://site.com/`), while phishing URLs often have a long path. With the full URL, the model mostly learns this difference in format. With the path removed from both classes, accuracy drops to 83%. That is the figure to remember.

## How it works

1. `src/fetch_real_data.py` downloads phishing URLs (Phishing.Database, OpenPhish) and legitimate domains (Tranco list).
2. `src/features.py` computes 15 features: lengths, character counts, Shannon entropy, IP address in the host, suspicious words.
3. `src/train.py` trains XGBoost and records the run and the model with MLflow.
4. `src/eval_honest.py` compares full URLs with host names only and writes `results_honest.md`.
5. `src/api.py` serves the model (`/predict`, `/health`) and logs predictions in SQLite.
6. `ui/app.py` is the Streamlit interface, with a data drift report (Evidently).

## Run

On Windows, with Python 3.11, run `run_all.bat`. It installs the dependencies, downloads the data, trains and evaluates the model.

Then start the API and the interface in two terminals, from the project folder:

```
.venv\Scripts\python.exe -m uvicorn api:app --app-dir src --port 8000
.venv\Scripts\python.exe -m streamlit run ui/app.py
```

The public lists change every day, so your results may differ slightly. The data is not included, because it contains live phishing links. Do not open them.

## Limits

- The served model uses the full URL, so it has the format bias described above. It wrongly flags legitimate pages that have a path: for example, a course page on `insa-hautsdefrance.fr` is classified as phishing.
- It looks only at the text of the URL, not at the page content or the age of the domain.
- Next step: collect legitimate URLs with realistic paths.
