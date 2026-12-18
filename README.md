# ScoreSheet ML

An end-to-end automated machine learning web application built for the KDD course project. Upload a labeled CSV to compare classifiers by cross-validated macro F1 and compare K-Means with hierarchical clustering by silhouette score. The dashboard includes model rankings and a downloadable report, with an optional narrative from Groq.

---

## Interactive demo

[Open the live demo](https://tushargarje750-alt.github.io/scoresheet-ml/) or save the [standalone HTML file](demo/index.html) for offline use. Explore recorded runs for Iris, Wine, Diabetes and Baseball. The page includes fold scores, cluster comparisons and downloadable local reports. It works offline without credentials. Run the application below to analyze your own CSV.

## Project Structure

```
scoresheet-ml/
├── backend/                  # FastAPI Python server
│   ├── agent/                # Groq LLM report generation
│   ├── api/                  # REST API routes
│   ├── core/                 # Pipeline orchestrator
│   ├── data/                 # CSV loader utilities
│   ├── evaluation/           # Classification & clustering metrics
│   ├── intelligence/         # Dataset analyzer & model selector
│   ├── models/               # ML model definitions (classification, clustering)
│   ├── preprocessing/        # Scikit-learn pipeline builder
│   ├── app.py                # FastAPI app entry point
│   ├── config.py             # Configuration & environment variables
│   ├── .env                  # API keys (not committed — see setup below)
│   └── venv/                 # Python virtual environment
└── frontend/                 # Next.js TypeScript frontend
    ├── app/                  # Next.js app router pages
    ├── components/           # React UI components
    ├── lib/                  # Utility functions
    └── types/                # TypeScript type definitions
```

---

## Prerequisites

- **Python 3.11+**
- **Node.js 20.9+** and **npm**
- An optional **Groq API key** (free tier at [Groq Console](https://console.groq.com/keys))

---

## Setup & Installation

### 1. Clone / Download the Project

Place the `scoresheet-ml` folder somewhere on your machine.

### 2. Backend Setup

```bash
cd scoresheet-ml/backend
```

**Create and activate a virtual environment:**

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

**Install dependencies:**

```bash
pip install fastapi uvicorn python-dotenv python-multipart \
            scikit-learn pandas numpy scipy
```

**Configure your API key:**

For Groq reports, create `backend/.env` with your key. Leave it absent to use the built-in report generator. The backend sends aggregate dataset statistics and model scores to Groq. It excludes CSV rows and column names. Set `GROQ_MODEL` to override the default `llama-3.3-70b-versatile`. Keep the key in the backend environment and out of browser code and static demos.

```env
GROQ_API_KEY="your-groq-api-key-here"
```

### 3. Frontend Setup

```bash
cd scoresheet-ml/frontend
npm install
```

---

## Running the Application

You need **two terminals** running at the same time — one for the backend and one for the frontend.

### Terminal 1 — Start the Backend

```bash
cd scoresheet-ml/backend
source venv/bin/activate   # Windows: venv\Scripts\activate
uvicorn app:app --reload
```

The backend API will be available at: `http://localhost:8000`

### Terminal 2 — Start the Frontend

```bash
cd scoresheet-ml/frontend
npm run dev
```

Open your browser and go to: `http://localhost:3000`

---

## How to Use

1. **Open** `http://localhost:3000` in your browser.
2. **Upload a CSV file** by dragging and dropping it onto the upload area, or clicking to browse.
3. **(Optional)** Specify the target column name. If left blank, the last column is used automatically.
4. **Click Analyze** — the pipeline runs automatically:
   - Dataset analysis (shape, missing values, class distribution)
   - Classification target preparation
   - Model training with 5-fold cross-validation (Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest)
   - Clustering (K-Means vs Hierarchical, silhouette score comparison)
   - AI-generated report via Groq (falls back to a rule-based report if API is unavailable)
5. **View results** — model rankings, metrics, clustering scores, and the full AI report are displayed in the dashboard.

---

## KDD Pipeline Phases

| Phase | What Happens |
|-------|-------------|
| **Data Collection** | CSV uploaded via the web interface |
| **Preprocessing** | Missing value imputation (mean), standard scaling |
| **Target preparation** | Encodes string class labels and bins continuous numeric targets for classification |
| **Model Selection** | Recommends models based on dataset size and dimensionality |
| **Training & Evaluation** | 5-fold cross-validation, F1-score (macro), std deviation |
| **Clustering** | K-Means and Hierarchical clustering with silhouette scoring |
| **Knowledge Discovery** | Groq LLM generates a structured analysis report |

---

## API Endpoint

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/analyze` | Upload a CSV file and receive full ML pipeline results as JSON |

**Request:** `multipart/form-data` with fields:
- `file` — the CSV file
- `target_col` *(optional)* — name of the target column

**Response:** JSON containing `task`, `analysis`, `supervised_results`, `best_model`, `clustering_results`, and `agent_report`.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS |
| UI Components | Radix UI, Recharts, Framer Motion |
| Backend | FastAPI, Uvicorn, Python 3.13 |
| ML | scikit-learn (Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest) |
| LLM | Groq Chat Completions API |
| Data | pandas, NumPy, SciPy |

---

## Troubleshooting

**Backend won't start — `ModuleNotFoundError`**
Make sure your virtual environment is activated and all packages are installed.

**Groq API errors / quota exceeded**
The system automatically falls back to a rule-based report generator — results will still appear, just without the LLM narrative.

**Frontend can't reach the backend**
Ensure the backend is running on port `8000`. CORS is open to all origins in development mode.

**CSV upload fails**
Only `.csv` files are accepted. Make sure your file has a header row and a target column and at least one feature column.
