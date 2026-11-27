# SentimentAI

SentimentAI is a modular customer feedback analysis project. It uses a TensorFlow/Keras LSTM to classify review sentences as **Negative**, **Neutral**, or **Positive**, serves predictions through FastAPI, and presents them in a Streamlit dashboard.

> **Project status:** the DynaSent Round 1 pipeline ran in Colab and was reproduced locally. The raw dataset, prepared arrays, trained checkpoint, tokenizer, exploration outputs, training history, and held-out metrics are present in the workspace. Local FastAPI prediction and Streamlit dashboard flows have been smoke-tested. Test accuracy is 61.54% and macro F1 is 59.08%.

## Project layout

- `configs/` — data, model, and training settings.
- `data/` — local raw, interim, and processed datasets (not committed).
- `Artifacts/` — the saved inference model, tokenizer, preprocessing metadata, and dashboard reports required to run the app; included in GitHub.
- `src/sentiment_ai/` — reusable application modules.
- `Scripts/` — data preparation, training, and evaluation entry points.
- `tests/` — unit and integration tests.
- `docs/` — architecture, methodology, API, and final report.

## Environment

Use a 64-bit Python version supported by the pinned TensorFlow release. The artifacts were saved with TensorFlow 2.21.0/Keras 3.13.2. Python 3.11 is installed on the development machine and is suitable for the Windows CPU runtime; Python 3.14 is not suitable for this dependency set.

```powershell
# This machine has Python 3.11 here, although its `py` launcher does not list it.
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Copy `.env.example` to `.env` only if you need local overrides. Do not put secrets in source control.

## Prepare the Colab upload

The local machine does not need TensorFlow just to package the source. From the project root, run:

```powershell
python Scripts/package_colab.py
```

The command prints the source ZIP path and chooses a new filename if an earlier package already exists. In Colab, use **File → Upload notebook** to open `notebooks/00_colab_workflow.ipynb`, then run its cells from top to bottom. When prompted, upload the ZIP path printed by the command. The setup overlays updated source files into `/content/SentimentAi` and preserves `data/raw`, so applying a code fix does not remove a dataset already downloaded in the runtime. The notebook installs dependencies, runs tests, downloads the dataset only if it is missing, prepares/trains/evaluates the model, and downloads an `Artifacts` ZIP.

## Dataset

The selected source is the official DynaSent Round 1 Yelp JSONL. Exploration reported 94,459 source rows and 80,317 rows after label/text/duplicate cleaning. The cleaned sentiment counts were 14,003 negative, 44,967 neutral, and 21,347 positive. Preparation retained 80,300 tokenizable rows for group-aware splits: 63,680 train, 8,268 validation, and 8,352 test. See [data/README.md](data/README.md) for provenance and limitations. The raw data is local and excluded from Git and the source ZIP.

## Data preparation and training

If the configured JSONL file is not present, run the downloader once. If you placed it manually, skip the downloader. Then run:

```powershell
python Scripts/explore_dataset.py
python Scripts/prepare_data.py
python Scripts/train_model.py
python Scripts/evaluate_model.py
```

Download the dataset with `python Scripts/download_dataset.py` only when `data/raw/dynasent-v1.1-round01-yelp-train.jsonl` is absent. The downloader refuses to overwrite an existing file.

These commands are separate from serving; starting the API or dashboard never trains a model. Training should run in Google Colab or another stable TensorFlow-supported runtime if the local machine does not have a compatible Python version. The workflow is in [notebooks/00_colab_workflow.ipynb](notebooks/00_colab_workflow.ipynb). Copy the generated `Artifacts/` model, tokenizer, and metadata back into the project for serving.

## Run the application

With the trained artifacts present, use two terminals from the project root:

```powershell
python -m uvicorn sentiment_ai.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
streamlit run src/sentiment_ai/dashboard/app.py
```

The dashboard calls FastAPI over HTTP. Set `SENTIMENTAI_API_URL` if the API is hosted somewhere other than `http://127.0.0.1:8000`. Swagger UI is available at `http://127.0.0.1:8000/docs` while the API is running.

## Development

Run the unit and integration suite with `python -m pytest` after dependency installation. The project follows the phase roadmap in the saved brief: data, preprocessing, LSTM, evaluation, inference, API, dashboard, integration tests, and complete documentation.


## Deploy from GitHub

The repository includes the saved model, tokenizer, and dashboard metadata needed at runtime. Raw DynaSent data, processed training arrays, virtual environments, temporary ZIP packages, and caches remain excluded. The trained model file is about 31 MB, within GitHub's per-file size limit.

Deploy two Python web services from the repository root:

1. **API service** — build command: python -m pip install -r requirements.txt && python -m pip install -e .; start command: python -m uvicorn sentiment_ai.api.main:app --host 0.0.0.0 --port $PORT.
2. **Dashboard service** — use the same build command; start command: python -m streamlit run src/sentiment_ai/dashboard/app.py --server.address 0.0.0.0 --server.port $PORT. Set SENTIMENTAI_API_URL to the API service's reachable base URL.

Use the deployment provider's Python 3.11 runtime. Keep .env and credentials out of GitHub. The Git repository has no remote configured yet; add your GitHub repository as origin before pushing.
## Limitations

Predictions and confidence scores will depend on the selected dataset and trained model. Neutral sentiment can be ambiguous, and confidence is not a guarantee of correctness. The report records actual held-out results and observed limitations after training and evaluation.


