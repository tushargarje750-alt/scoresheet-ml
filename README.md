# ScoreSheet ML

Upload a labeled CSV and compare five classifiers by cross-validated macro F1, next to a random-guess baseline that shows whether any of them learned something useful. The app also compares K-Means with hierarchical clustering and writes a downloadable report. Built for the KDD course project.

**[Open the live demo](https://tushargarje750-alt.github.io/scoresheet-ml/)** to explore recorded runs without installing anything.

![Model comparison for the Wine dataset](docs/comparison.png)

## Results on the bundled samples

| Dataset | Rows | Best model | Macro F1 (mean ± std) | Random guessing |
|---------|------|------------|-----------------------|-----------------|
| Iris | 150 | KNN | 0.973 ± 0.025 | 0.343 |
| Wine | 178 | Logistic Regression | 0.983 ± 0.014 | 0.299 |
| Diabetes (grouped target) | 442 | Random Forest | 0.563 ± 0.036 | 0.328 |
| Random numbers (control) | 200 | None clearly beats guessing | 0.529 ± 0.087 | 0.492 |

The last row is a control. Its columns have baseball names but the values behave like independent random numbers, so a trustworthy tool should find nothing in it.

## How it works

1. **Load.** Reads comma, semicolon or tab separated files. Checks the target and reports problems in plain language.
2. **Prepare the target.** Text labels become classes. A numeric target with more than 20 different values is grouped into Low, Medium and High, and the dashboard says so.
3. **Prepare the features.** Constant columns and row IDs are left out. Numeric columns are mean-imputed and standardized. Text columns are one-hot encoded.
4. **Train.** Logistic Regression, KNN, Naive Bayes, Decision Tree and Random Forest run on the same five shuffled, stratified folds. KNN is skipped above 10,000 rows. Steps that learn from the features, such as imputation and scaling, are fitted inside each fold, so test rows never influence them.
5. **Select.** Models are ranked by `mean F1 − 0.5 × std`, which favors consistent scores.
6. **Check against guessing.** The best model counts as clearly better only if `mean − 2 × std` is above the random-guess score.
7. **Cluster.** K-Means and hierarchical clustering split the features into two groups and are compared by silhouette score. Above 5,000 rows, a random sample is used.
8. **Report.** Built from the measured values, or written by a Groq language model if you add a key.

### Limits

- The selected model's score is slightly optimistic, because the same folds choose the model and measure it. Use a separate test set for a final estimate.
- Models use default settings. There is no hyperparameter tuning.
- Regression is not supported. Continuous targets are grouped into classes.
- The cluster count is fixed at two.
- Files can be up to 10 MB. A file that size can take a couple of minutes.

## Run it locally

You need **Python 3.11+** and **Node.js 20.9+**.

```bash
git clone https://github.com/tushargarje750-alt/scoresheet-ml.git
cd scoresheet-ml
```

**Terminal 1: backend**

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

**Terminal 2: frontend**

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 and upload a CSV, such as `backend/sample_data/wine.csv`. Leave the target blank to use the last column.

To run without the web interface: `python main.py --csv sample_data/wine.csv --target class`

### Optional settings

Create `backend/.env`:

```env
GROQ_API_KEY="your-key"
GROQ_MODEL="openai/gpt-oss-120b"
ALLOWED_ORIGINS="https://your-frontend.example"
```

| Setting | Purpose |
|---------|---------|
| `GROQ_API_KEY` | Turns on language model reports. Get a key from the [Groq Console](https://console.groq.com/keys). Only aggregate statistics and scores are sent, never rows or column names. |
| `GROQ_MODEL` | Replaces the default model. Groq retires models regularly, so check its [deprecations page](https://console.groq.com/docs/deprecations) if reports stop coming from Groq. |
| `ALLOWED_ORIGINS` | Comma-separated websites that may call the API, besides localhost. |

If the backend runs somewhere other than `http://localhost:8000`, set `NEXT_PUBLIC_API_URL` for the frontend.

## API

`POST /analyze` takes `multipart/form-data` with `file` (a CSV) and an optional `target_col`. It returns JSON with `task`, `analysis`, `supervised_results`, `best_model`, `baseline`, `clustering_results`, `agent_report` and `report_source`.

| Status | Meaning |
|--------|---------|
| 400 | Not a `.csv` file |
| 413 | Larger than 10 MB |
| 422 | The dataset cannot be analyzed. `detail` says what to fix. |

## Development

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest
cd frontend && npm run lint && npm run build
python scripts/build_demo.py    # from the project root: re-records demo/index.html
```

The same tests run on GitHub for every push to `main`.

```
backend/
  api/             POST /analyze
  core/            Pipeline orchestrator
  data/            CSV loading, validation, target and feature checks
  preprocessing/   Imputation, scaling, one-hot encoding
  models/          Classifier registry and clustering models
  evaluation/      Cross-validation, baseline and silhouette scores
  intelligence/    Dataset statistics, model selection and ranking
  agent/           Groq and built-in reports
  sample_data/     Bundled CSVs
  tests/           API tests
frontend/          Next.js dashboard
demo/              Standalone demo page
scripts/           Demo builder
```

**Stack:** FastAPI, scikit-learn, pandas · Next.js 16, React 19, TypeScript, Tailwind CSS, Recharts · Groq (optional)
