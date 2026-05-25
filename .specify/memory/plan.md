# Implementation Plan: Mini AI Model Dashboard

**Branch**: `001-mini-ai-model-dashboard` | **Date**: 2026-05-25 | **Spec**: `.specify/memory/spec.md`

## Summary

Build a single-page Streamlit dashboard that lets users upload a CSV dataset,
train a Scikit-learn Random Forest classifier, visualize training performance
with simulated epoch curves, run predictions interactively, and view model
evaluation metrics — all in one browser session with no backend server.

## Technical Context

**Language/Version**: Python 3.11+

**Primary Dependencies**: Streamlit, Scikit-learn, Plotly, Pandas, NumPy

**Storage**: None — all state lives in `st.session_state` for the session duration

**Testing**: Manual — run `streamlit run app.py` and verify each section

**Target Platform**: Desktop browser (localhost)

**Project Type**: Data/ML dashboard web app (Streamlit)

**Performance Goals**: Training < 5 seconds, page load < 2 seconds

**Constraints**: Offline capable, no API keys, no database

**Scale/Scope**: Single user, datasets up to 10,000 rows

## Constitution Check

- Modular Architecture: Each section is a separate `src/` module ✅
- Session State Discipline: Only permitted keys used ✅
- Scikit-learn Only: No PyTorch/TF ✅
- Plotly only for charts ✅
- Input validation on file upload ✅

## Project Structure

### Source Code

```text
mini-ai-dashboard/
├── app.py                  # Entry point — Streamlit layout + section routing
├── requirements.txt        # All dependencies pinned
├── README.md               # Setup and usage instructions
├── src/
│   ├── __init__.py
│   ├── dataset.py          # File upload, validation, summary stats
│   ├── training.py         # Model training, simulated epoch history
│   ├── prediction.py       # Single-row prediction interface
│   ├── results.py          # Metrics: accuracy, precision, recall, F1
│   └── charts.py           # All Plotly chart factory functions
└── data/
    └── sample_iris.csv     # Sample dataset for quick demo
```

## Phase 1 — Project Setup

### Tasks
1. Create project folder structure (src/, data/)
2. Write `requirements.txt`
3. Write `README.md` with setup steps
4. Create `src/__init__.py`
5. Add sample `data/sample_iris.csv`

## Phase 2 — Dataset Module (`src/dataset.py`)

### Responsibilities
- `validate_upload(file)` → raises `ValueError` with user-friendly message if invalid
- `load_dataframe(file)` → returns `pd.DataFrame`
- `get_summary(df, target_col)` → returns dict: `{rows, classes, class_count, missing, dropped}`
- `preprocess(df, target_col)` → drops NaN rows, returns `(X, y, feature_names, class_labels)`

### Streamlit Section: "Dataset Summary"
- `st.file_uploader` for CSV
- `st.selectbox` for target column
- 4 metric cards: Total Samples, Classes, Missing Values, Dropped Rows
- `st.dataframe` styled preview of first 5 rows

## Phase 3 — Training Module (`src/training.py`)

### Responsibilities
- `train_model(X, y)` → returns fitted `RandomForestClassifier` Pipeline
- `simulate_history(final_accuracy, epochs=20)` → returns list of
  `{epoch, accuracy, loss}` dicts with realistic curves

### Simulated Epoch Curve Logic
```
accuracy[i] = final_accuracy * (1 - exp(-3 * i/epochs))  + small noise
loss[i] = 1.0 * exp(-2 * i/epochs) + small noise
```
This produces smooth, realistic-looking training curves without real per-epoch data.

### Streamlit Section: "Training Performance"
- "Train Model" button (disabled until dataset loaded + target selected)
- Spinner during training
- 3 metric cards: Final Accuracy, Final Loss, Epochs
- Plotly line chart: Accuracy vs Epoch
- Plotly line chart: Loss vs Epoch

## Phase 4 — Results Module (`src/results.py`)

### Responsibilities
- `evaluate_model(model, X_test, y_test, class_labels)` → returns `ModelMetrics` dict
- `ModelMetrics`: `{accuracy, precision, recall, f1, confusion_matrix_array}`

### Streamlit Section: "Model Results"
- 4 metric cards: Accuracy, Precision, Recall, F1-Score (formatted as %)
- Plotly heatmap: Confusion Matrix with class label annotations

## Phase 5 — Prediction Module (`src/prediction.py`)

### Responsibilities
- `predict_single(model, feature_values, feature_names, class_labels)` → returns
  `{predicted_class, confidence}`

### Streamlit Section: "Prediction Panel"
- One `st.number_input` per feature column (labeled with column name)
- "Predict" button
- Result card showing: Predicted Class (large font) + Confidence %

## Phase 6 — Charts Module (`src/charts.py`)

All factory functions return Plotly `Figure` objects:
- `accuracy_chart(history)` → line chart, green, Accuracy vs Epoch
- `loss_chart(history)` → line chart, red, Loss vs Epoch
- `confusion_matrix_chart(cm, class_labels)` → heatmap, Blues colorscale

## Phase 7 — Main App (`app.py`)

Streamlit page layout:
```
st.set_page_config(layout="wide", page_title="Mini AI Model Dashboard")

Sidebar:
  - App title + description
  - File uploader (calls dataset module)
  - Target column selector

Main area (4 sections, shown sequentially as state is populated):
  Section 1: Dataset Summary     (visible after upload)
  Section 2: Training Performance (visible after train clicked)
  Section 3: Model Results        (visible after training)
  Section 4: Prediction Panel     (visible after training)
```

## Complexity Tracking

No constitution violations. All sections follow the modular, session-state-only
architecture defined in the constitution.
