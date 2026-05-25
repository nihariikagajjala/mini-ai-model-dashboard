# Feature Specification: Mini AI Model Dashboard

**Feature Branch**: `001-mini-ai-model-dashboard`

**Created**: 2026-05-25

**Status**: Draft

## User Scenarios & Testing

### User Story 1 - Dataset Upload & Summary (Priority: P1)

A user uploads a CSV file and immediately sees a summary of the dataset —
total records, number of classes, missing values count, and a styled preview
of the first 5 rows. The user then selects which column is the target (label).

**Why this priority**: Without a dataset, nothing else works. This is the entry
point for the entire pipeline.

**Independent Test**: Upload `iris.csv`, see 150 rows, 3 classes, 0 missing
values, and a clean preview table — without running any training.

**Acceptance Scenarios**:

1. **Given** no file uploaded, **When** user opens the dashboard, **Then** a
   file uploader is shown with instructions and no other section is visible.
2. **Given** a valid CSV is uploaded, **When** file is processed, **Then**
   dataset summary card shows: total samples, class count, missing value count.
3. **Given** a CSV with missing values, **When** file is processed, **Then**
   a warning is shown and rows with NaN are auto-dropped before training.
4. **Given** a non-CSV file uploaded, **When** upload is attempted, **Then**
   an error message is shown: "Only .csv files are supported."
5. **Given** a CSV with fewer than 10 rows, **When** uploaded, **Then** an
   error message is shown: "Dataset too small — minimum 10 rows required."

---

### User Story 2 - Model Training & Performance Visualization (Priority: P2)

After uploading a dataset and selecting a target column, the user clicks
"Train Model". A Random Forest classifier trains, and training performance
is displayed as two Plotly line charts: Accuracy vs Epoch and Loss vs Epoch
(simulated curves), plus a summary row showing final accuracy, loss, and
number of epochs.

**Why this priority**: Core value proposition — showing training metrics
visually is the main differentiator from just printing numbers in a terminal.

**Independent Test**: Upload `iris.csv`, select `species` as target, click
Train — see both charts rendered and final accuracy above 90%.

**Acceptance Scenarios**:

1. **Given** a dataset is loaded and target column selected, **When** user
   clicks "Train Model", **Then** training completes and both charts render.
2. **Given** training is complete, **When** charts render, **Then** Accuracy
   curve goes upward and Loss curve goes downward across epochs.
3. **Given** training is complete, **When** summary row renders, **Then**
   accuracy, loss (final epoch), and epoch count are shown as metric cards.

---

### User Story 3 - Prediction Panel (Priority: P3)

After training, the user can manually enter feature values (one input per
feature column) and click "Predict". The dashboard shows the predicted class
label and the confidence percentage.

**Why this priority**: Brings the model to life — users can interact with
what they trained. Lower priority because it depends on training being done first.

**Independent Test**: Train on `iris.csv`, enter feature values `[5.1, 3.5, 1.4, 0.2]`,
click Predict — output should show "setosa" with confidence > 90%.

**Acceptance Scenarios**:

1. **Given** a model is trained, **When** user fills all feature inputs and
   clicks "Predict", **Then** predicted class and confidence % are displayed.
2. **Given** a model is not trained, **When** user visits prediction section,
   **Then** a message reads: "Train a model first to use predictions."
3. **Given** user leaves a feature input empty, **When** Predict is clicked,
   **Then** an inline error asks user to fill all fields.

---

### User Story 4 - Model Results Section (Priority: P4)

After training, a Model Results section shows: Accuracy, Precision, Recall,
F1-Score as metric cards, plus a confusion matrix heatmap.

**Why this priority**: Gives users a professional ML evaluation view. Useful
for understanding model quality beyond just accuracy.

**Independent Test**: After training, scroll to Model Results — see 4 metric
cards and a colored confusion matrix.

**Acceptance Scenarios**:

1. **Given** training is complete, **When** Model Results section renders,
   **Then** Accuracy, Precision, Recall, F1-Score are shown as Streamlit
   metric cards with values between 0.0 and 1.0.
2. **Given** training is complete, **When** confusion matrix renders, **Then**
   it is a Plotly heatmap with correct class labels on both axes.

---

### Edge Cases

- What if the CSV has only one class in the target column? Show error:
  "Target column must have at least 2 unique classes."
- What if all columns are numeric but user picks a float column as target?
  Allow it — Scikit-learn will treat unique floats as classes (show a warning
  if unique class count > 20).
- What if the dataset has more features than rows? Show warning but allow training.
- What if the user re-uploads a dataset after training? Reset session state
  (clear model, metrics, history) and restart from Dataset Summary.

## Requirements

### Functional Requirements

- **FR-001**: System MUST accept only `.csv` files for dataset upload.
- **FR-002**: System MUST display dataset summary (rows, classes, missing values, preview) immediately after upload.
- **FR-003**: System MUST allow user to select the target column from a dropdown of CSV column names.
- **FR-004**: System MUST train a Random Forest Classifier using Scikit-learn on the uploaded data.
- **FR-005**: System MUST display simulated Accuracy vs Epoch and Loss vs Epoch line charts using Plotly.
- **FR-006**: System MUST display Accuracy, Precision, Recall, F1-Score as metric cards after training.
- **FR-007**: System MUST display a Plotly confusion matrix heatmap after training.
- **FR-008**: System MUST provide a prediction interface where users input feature values and receive a class prediction + confidence.
- **FR-009**: System MUST validate all user inputs (file type, minimum rows, target column, feature inputs).
- **FR-010**: System MUST auto-drop rows with missing values and inform the user how many rows were dropped.

### Key Entities

- **Dataset**: A user-uploaded CSV. Attributes: rows, columns, target column name, feature columns, missing value count.
- **TrainedModel**: A fitted Scikit-learn Pipeline. Attributes: classifier, feature names, class labels.
- **TrainingHistory**: Simulated per-epoch metrics. Attributes: list of {epoch, accuracy, loss}.
- **ModelMetrics**: Evaluation results. Attributes: accuracy, precision, recall, f1_score, confusion_matrix.
- **Prediction**: Single inference result. Attributes: input_features, predicted_class, confidence.

## Success Criteria

- **SC-001**: User can upload a CSV and see the dataset summary in under 2 seconds.
- **SC-002**: Model trains and charts render in under 5 seconds for datasets up to 10,000 rows.
- **SC-003**: All 4 dashboard sections are visible and functional after one training run.
- **SC-004**: Prediction panel returns a result on the first click with valid inputs.
- **SC-005**: Invalid file uploads show clear, user-friendly error messages without crashing.

## Assumptions

- Users have Python 3.11+ and can run `streamlit run app.py` locally.
- Input datasets are tabular (CSV) — no image datasets in this scope.
- The target column contains categorical class labels (strings or integers).
- Mobile/responsive layout is out of scope — desktop browser only.
- No authentication or user accounts required.
- Training epoch curves are simulated (not real per-epoch callbacks) to keep Scikit-learn compatibility.
