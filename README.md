# Mini AI Model Dashboard

A Streamlit dashboard built with Spec-Driven Development (Spec-Kit) that lets you upload a CSV dataset, train a Random Forest model, and explore results visually.

## Features

- **Dataset Summary** — total records, classes, missing values, styled preview
- **Training Performance** — Accuracy & Loss curves (Plotly line charts)
- **Model Results** — Accuracy, Precision, Recall, F1-Score + Confusion Matrix heatmap
- **Prediction Panel** — enter feature values, get predicted class + confidence

## Tech Stack

- Python 3.11+
- Streamlit
- Scikit-learn (Random Forest)
- Plotly
- Pandas / NumPy

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd mini-ai-model-dashboard

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the dashboard
streamlit run app.py
```

Open your browser at `http://localhost:8501`

## Quick Demo

1. Click **Upload Dataset** in the sidebar
2. Select `data/sample_iris.csv` (included)
3. Choose `species` as the target column
4. Click **Train Model**
5. Explore charts, metrics, and predictions

## Project Structure

```
├── app.py                  # Main Streamlit app
├── requirements.txt
├── src/
│   ├── dataset.py          # Upload, validation, preprocessing
│   ├── training.py         # Model training + simulated epoch curves
│   ├── results.py          # Evaluation metrics
│   ├── prediction.py       # Single-row prediction
│   └── charts.py           # Plotly chart factories
└── data/
    └── sample_iris.csv     # Sample dataset (150 rows, 3 classes)
```

## Built With

This project was built using [Spec-Kit](https://github.com/github/spec-kit) — a Spec-Driven Development toolkit for AI-assisted coding.
