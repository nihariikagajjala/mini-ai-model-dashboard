# Mini AI Model Dashboard Constitution

## Core Principles

### I. Modular Architecture (NON-NEGOTIABLE)
Each dashboard section MUST live in its own Python module under `src/`:
- `dataset.py` — dataset upload and summary logic
- `training.py` — model training and metrics
- `prediction.py` — prediction interface
- `results.py` — model evaluation results
- `charts.py` — all Plotly chart factory functions

No cross-module imports except through `app.py`. Each module must be independently testable.

### II. Session State Discipline
The only shared mutable state allowed is `st.session_state`. Permitted keys:
- `st.session_state.df` — the uploaded DataFrame
- `st.session_state.model` — the trained Scikit-learn model
- `st.session_state.metrics` — dict of accuracy/precision/recall/F1
- `st.session_state.history` — list of dicts with epoch, accuracy, loss (simulated)

Global variables and module-level mutation are FORBIDDEN.

### III. Scikit-learn Only (NON-NEGOTIABLE)
ML backend MUST use Scikit-learn exclusively. PyTorch and TensorFlow are out of scope.
- Default model: Random Forest Classifier
- Training MUST complete in under 5 seconds on any standard CSV dataset
- Use `train_test_split` with `test_size=0.2, random_state=42` consistently

### IV. Plotly for All Visualizations
Every chart MUST use `plotly.express` or `plotly.graph_objects`. Matplotlib and Seaborn are forbidden.
Charts required:
- Accuracy vs Epoch (line chart, simulated training curve)
- Loss vs Epoch (line chart, simulated training curve)
- Confusion Matrix (heatmap)
- Class distribution (bar chart)

### V. Input Validation at Every Boundary
All user-uploaded files MUST be validated before processing:
- File type: only `.csv` accepted for datasets
- Minimum rows: 10
- Target column must be selectable by user, not hardcoded
- Missing value count displayed; rows with NaN dropped automatically with a warning shown

## Technology Stack

- **Language**: Python 3.11+
- **UI Framework**: Streamlit (latest stable)
- **ML Library**: Scikit-learn
- **Visualization**: Plotly Express + Plotly Graph Objects
- **Data**: Pandas + NumPy
- **No external API calls** — fully offline capable

## Development Workflow

- Entry point is `app.py` at project root
- All source modules in `src/` directory
- `requirements.txt` MUST be kept up to date
- Run with: `streamlit run app.py`
- No unit test framework required for this scope — manual verification via Streamlit UI

## Governance

This constitution supersedes all ad-hoc decisions. Any change to the tech stack or module structure requires updating this document first.
Amendments must increment the version number:
- MAJOR: stack replacement or architectural overhaul
- MINOR: new module or section added
- PATCH: wording, clarification, constraint refinement

**Version**: 1.0.0 | **Ratified**: 2026-05-25 | **Last Amended**: 2026-05-25
