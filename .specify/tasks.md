# Tasks: Mini AI Model Dashboard

**Spec**: `.specify/memory/spec.md` | **Plan**: `.specify/memory/plan.md`

## Phase 1: Project Setup

**Purpose**: Create folder structure, requirements, sample data, and README.

- [ ] T001 Create project folders: `src/`, `data/`
- [ ] T002 Create `requirements.txt` with pinned dependencies
- [ ] T003 [P] Create `src/__init__.py`
- [ ] T004 [P] Add `data/sample_iris.csv` sample dataset
- [ ] T005 Create `README.md` with setup and run instructions

---

## Phase 2: Core Infrastructure (Shared — blocks all stories)

**Purpose**: `src/charts.py` module — all chart factories used by every section.

- [ ] T006 [P] Create `src/charts.py` with `accuracy_chart(history)` → Plotly line chart (green)
- [ ] T007 [P] Create `accuracy_chart` and `loss_chart(history)` → Plotly line chart (red)
- [ ] T008 [P] Add `confusion_matrix_chart(cm, class_labels)` → Plotly heatmap (Blues colorscale)

**Checkpoint**: `src/charts.py` done — all 3 chart factories return valid Plotly figures.

---

## Phase 3: User Story 1 — Dataset Upload & Summary (P1) 🎯 MVP

**Goal**: User uploads CSV → sees summary stats + styled preview.

**Independent Test**: Upload `data/sample_iris.csv`, see 150 rows, 3 classes, 0 missing values.

### Implementation

- [ ] T009 [US1] Create `src/dataset.py` with `validate_upload(file)` — check file type + min 10 rows
- [ ] T010 [US1] Add `load_dataframe(file)` to `src/dataset.py` — returns `pd.DataFrame`
- [ ] T011 [US1] Add `get_summary(df, target_col)` to `src/dataset.py` — returns `{rows, classes, class_count, missing, dropped}`
- [ ] T012 [US1] Add `preprocess(df, target_col)` to `src/dataset.py` — drops NaN, returns `(X, y, feature_names, class_labels)`
- [ ] T013 [US1] Build Dataset Summary section in `app.py`:
  - Sidebar: `st.file_uploader` (CSV only) + `st.selectbox` for target column
  - Main: 4 metric cards (Total Samples, Classes, Missing Values, Dropped Rows)
  - Styled DataFrame preview (first 5 rows)
- [ ] T014 [US1] Add validation error messages (wrong file type, too few rows, single class)

**Checkpoint**: Upload CSV → summary visible. No other section shown yet.

---

## Phase 4: User Story 2 — Training & Performance Charts (P2)

**Goal**: "Train Model" button → trains RF → shows accuracy/loss charts.

**Independent Test**: Upload iris CSV, pick `species` target, click Train → both charts appear, accuracy > 90%.

### Implementation

- [ ] T015 [US2] Create `src/training.py` with `train_model(X, y)` — returns fitted `RandomForestClassifier` pipeline + `X_test, y_test`
- [ ] T016 [US2] Add `simulate_history(final_accuracy, epochs=20)` to `src/training.py` — returns list of `{epoch, accuracy, loss}` using exponential curves + noise
- [ ] T017 [US2] Build Training Performance section in `app.py`:
  - "Train Model" button (disabled until dataset loaded + target selected)
  - `st.spinner` during training
  - 3 metric cards: Final Accuracy, Final Loss, Epochs
  - Two Plotly charts side-by-side: Accuracy vs Epoch, Loss vs Epoch
- [ ] T018 [US2] Store `model`, `history`, `X_test`, `y_test` in `st.session_state` after training

**Checkpoint**: Train button works, charts render, metrics show.

---

## Phase 5: User Story 4 — Model Results (P4)

**Goal**: After training, show accuracy/precision/recall/F1 + confusion matrix.

**Independent Test**: After training on iris, 4 metric cards visible + confusion matrix heatmap with class labels.

### Implementation

- [ ] T019 [US4] Create `src/results.py` with `evaluate_model(model, X_test, y_test, class_labels)` — returns `{accuracy, precision, recall, f1, confusion_matrix_array}`
- [ ] T020 [US4] Build Model Results section in `app.py`:
  - 4 metric cards: Accuracy %, Precision %, Recall %, F1-Score %
  - Plotly heatmap confusion matrix (from `charts.confusion_matrix_chart`)
- [ ] T021 [US4] Store `metrics` dict in `st.session_state.metrics`

**Checkpoint**: Model Results section visible after training with all 4 metrics and heatmap.

---

## Phase 6: User Story 3 — Prediction Panel (P3)

**Goal**: User inputs feature values → gets predicted class + confidence.

**Independent Test**: After training on iris, enter `[5.1, 3.5, 1.4, 0.2]` → output "setosa" + confidence > 90%.

### Implementation

- [ ] T022 [US3] Create `src/prediction.py` with `predict_single(model, feature_values, feature_names, class_labels)` — returns `{predicted_class, confidence}`
- [ ] T023 [US3] Build Prediction Panel section in `app.py`:
  - One `st.number_input` per feature column (step=0.01, labeled with column name)
  - "Predict" button
  - Result display: predicted class (large `st.metric`) + confidence %
- [ ] T024 [US3] Show "Train a model first" message if no model in session state
- [ ] T025 [US3] Validate all feature inputs are filled before predicting

**Checkpoint**: All 4 sections visible and functional after one full run.

---

## Phase 7: Polish & Final Integration

**Purpose**: Layout, styling, reset behavior, README finalization.

- [ ] T026 [P] Set `st.set_page_config(layout="wide", page_title="Mini AI Model Dashboard")`
- [ ] T027 [P] Add sidebar app title, description, and "Reset / Upload New Dataset" button that clears `st.session_state`
- [ ] T028 [P] Add section dividers (`st.divider()`) and section headers between phases
- [ ] T029 [P] Ensure sections appear sequentially (Dataset → Training → Results → Prediction) only as state is populated
- [ ] T030 Finalize `README.md` with screenshots description and usage steps

---

## Dependencies & Execution Order

```
Phase 1 (Setup) → Phase 2 (Charts infra) → Phase 3 (Dataset, P1)
                                          → Phase 4 (Training, P2) — depends on Phase 3
                                          → Phase 5 (Results, P4)  — depends on Phase 4
                                          → Phase 6 (Prediction, P3) — depends on Phase 4
                                          → Phase 7 (Polish) — after all sections done
```

**[P]** = can run in parallel with other [P] tasks in the same phase.

---

## Notes

- Always test with `data/sample_iris.csv` first before any custom dataset
- Reset session state between test runs to avoid stale model state
- Run with: `streamlit run app.py`
