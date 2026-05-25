import streamlit as st
import pandas as pd

from src.dataset import validate_upload, load_dataframe, get_summary, preprocess
from src.training import train_model, simulate_history
from src.results import evaluate_model
from src.prediction import predict_single
from src import charts

st.set_page_config(
    page_title="Mini AI Model Dashboard",
    layout="wide",
    page_icon="🤖",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main { background-color: #f0f2f6; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1b4b 0%, #312e81 60%, #4338ca 100%);
    color: white;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small { color: white !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.2) !important; }

/* File uploader dropzone area */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.08) !important;
    border: 1.5px dashed rgba(255,255,255,0.4) !important;
    border-radius: 8px !important;
}

/* "Browse files" button — white bg, purple text, override all span/p inside */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background-color: white !important;
    border: none !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button p,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    color: #4338ca !important;
    font-weight: 600 !important;
}

/* Instruction text below the button */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span {
    color: rgba(255,255,255,0.6) !important;
    font-size: 0.78rem !important;
}

/* Selectbox */
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    border-radius: 8px !important;
    color: white !important;
}

/* Reset button */
section[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.15) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.25) !important;
}

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #4338ca 0%, #7c3aed 50%, #a855f7 100%);
    border-radius: 16px;
    padding: 40px 48px;
    color: white;
    margin-bottom: 24px;
}
.hero-banner h1 { font-size: 2.4rem; font-weight: 700; margin: 0 0 8px 0; color: white; }
.hero-banner p  { font-size: 1.05rem; opacity: 0.88; margin: 0; color: white; }

/* ── Section Headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 20px;
    border-radius: 10px;
    margin: 28px 0 18px 0;
    font-size: 1.15rem;
    font-weight: 600;
    color: white;
}
.section-dataset  { background: linear-gradient(90deg, #0ea5e9, #38bdf8); }
.section-training { background: linear-gradient(90deg, #22c55e, #4ade80); }
.section-results  { background: linear-gradient(90deg, #8b5cf6, #a78bfa); }
.section-predict  { background: linear-gradient(90deg, #f59e0b, #fbbf24); }

/* ── Stat Cards ── */
.stat-card {
    background: white;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-top: 4px solid;
    height: 100%;
}
.stat-card .stat-value {
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.1;
    margin: 4px 0;
}
.stat-card .stat-label {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6b7280;
    font-weight: 500;
}
.card-blue   { border-color: #0ea5e9; }
.card-green  { border-color: #22c55e; }
.card-orange { border-color: #f59e0b; }
.card-red    { border-color: #ef4444; }
.card-purple { border-color: #8b5cf6; }
.card-indigo { border-color: #6366f1; }

/* ── Metric Bar Cards (Model Results) ── */
.metric-bar-card {
    background: white;
    border-radius: 12px;
    padding: 20px 20px 16px 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    margin-bottom: 4px;
}
.metric-bar-card .bar-label {
    display: flex;
    justify-content: space-between;
    margin-bottom: 8px;
    font-weight: 600;
    font-size: 0.95rem;
}
.metric-bar-card .bar-track {
    height: 10px;
    background: #e5e7eb;
    border-radius: 99px;
    overflow: hidden;
}
.metric-bar-card .bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.6s ease;
}

/* ── Prediction Result Card ── */
.predict-result {
    background: linear-gradient(135deg, #1e1b4b, #4338ca);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    color: white;
    box-shadow: 0 8px 32px rgba(67,56,202,0.35);
    margin-top: 16px;
}
.predict-result .pred-label {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    opacity: 0.75;
    margin-bottom: 8px;
}
.predict-result .pred-class {
    font-size: 2.8rem;
    font-weight: 700;
    margin-bottom: 4px;
}
.predict-result .pred-confidence {
    font-size: 1.4rem;
    opacity: 0.88;
    font-weight: 500;
}

/* ── Feature Card (Welcome) ── */
.feature-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    text-align: center;
    height: 100%;
}
.feature-card .feat-icon { font-size: 2rem; margin-bottom: 8px; }
.feature-card .feat-title { font-weight: 600; font-size: 0.95rem; margin-bottom: 4px; }
.feature-card .feat-desc  { font-size: 0.82rem; color: #6b7280; }

/* ── Info/Warning Boxes ── */
.info-box {
    background: #eff6ff;
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.9rem;
    color: #1e40af;
    margin: 12px 0;
}
.warn-box {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.9rem;
    color: #92400e;
    margin: 12px 0;
}

/* ── Train Button ── */
div[data-testid="stButton"] button[kind="primary"],
.train-btn button {
    background: linear-gradient(90deg, #4338ca, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    font-size: 1rem !important;
    box-shadow: 0 4px 14px rgba(67,56,202,0.4) !important;
}

/* ── Divider ── */
hr { border-color: #e5e7eb !important; margin: 8px 0 !important; }

/* ── DataFrame ── */
.dataframe-container { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helper: styled stat card ─────────────────────────────────────────────────

def stat_card(label: str, value, color_class: str = "card-blue"):
    st.markdown(f"""
    <div class="stat-card {color_class}">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def metric_bar(label: str, value: float, color: str = "#8b5cf6"):
    pct = round(value * 100, 1)
    st.markdown(f"""
    <div class="metric-bar-card">
        <div class="bar-label">
            <span>{label}</span>
            <span style="color:{color}">{pct}%</span>
        </div>
        <div class="bar-track">
            <div class="bar-fill" style="width:{pct}%; background:{color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤖 Mini AI Dashboard")
    st.markdown("<p style='opacity:0.7;font-size:0.85rem;'>Upload a CSV · Train · Predict</p>", unsafe_allow_html=True)
    st.divider()

    uploaded_file = st.file_uploader("📂 Upload Dataset (.csv)", type=["csv"])

    if uploaded_file is not None:
        try:
            validate_upload(uploaded_file)
            if "df" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
                df = load_dataframe(uploaded_file)
                st.session_state.df = df
                st.session_state.file_name = uploaded_file.name
                for key in ["model", "metrics", "history", "X_test", "y_test",
                            "feature_names", "class_labels", "target_col"]:
                    st.session_state.pop(key, None)
        except ValueError as e:
            st.error(str(e))
            uploaded_file = None

    if "df" in st.session_state:
        df = st.session_state.df
        target_col = st.selectbox(
            "🎯 Target Column",
            options=df.columns.tolist(),
            index=len(df.columns) - 1,
        )
        st.session_state.target_col = target_col
        if len(df[target_col].unique()) > 20:
            st.warning(f"⚠️ {len(df[target_col].unique())} unique values — may not be a class label.")

        st.divider()
        st.markdown(f"<p style='font-size:0.8rem;opacity:0.7;'>File: {uploaded_file.name if uploaded_file else st.session_state.get('file_name','')}</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='font-size:0.8rem;opacity:0.7;'>{df.shape[0]} rows · {df.shape[1]} columns</p>", unsafe_allow_html=True)

    st.divider()
    if st.button("🔄 Reset Dashboard", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()



# ── Welcome Screen ────────────────────────────────────────────────────────────

if "df" not in st.session_state:
    st.markdown("""
    <div class="hero-banner">
        <h1>🤖 Mini AI Model Dashboard</h1>
        <p>Upload a dataset · Train a model · Explore predictions — all in one place.</p>
    </div>
    """, unsafe_allow_html=True)

    f1, f2, f3, f4, f5 = st.columns(5)
    features = [
        ("📊", "Dataset Summary", "Rows, classes, missing values & preview"),
        ("🏋️", "Train a Model", "Random Forest with one click"),
        ("📈", "Training Charts", "Accuracy & Loss curves"),
        ("📋", "Model Results", "Precision, Recall, F1 & Confusion Matrix"),
        ("🎯", "Predictions", "Enter values, get class + confidence"),
    ]
    for col, (icon, title, desc) in zip([f1, f2, f3, f4, f5], features):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feat-icon">{icon}</div>
                <div class="feat-title">{title}</div>
                <div class="feat-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        👈 <strong>Get started:</strong> Upload a CSV file from the sidebar. Try <code>data/sample_iris.csv</code> for a quick demo.
    </div>
    """, unsafe_allow_html=True)
    st.stop()


df = st.session_state.df
target_col = st.session_state.get("target_col", df.columns[-1])


# ── Section 1: Dataset Summary ────────────────────────────────────────────────

st.markdown('<div class="section-header section-dataset">📊 &nbsp; Dataset Summary</div>', unsafe_allow_html=True)

try:
    summary = get_summary(df, target_col)
except ValueError as e:
    st.error(str(e))
    st.stop()

if summary["dropped"] > 0:
    st.markdown(f'<div class="warn-box">⚠️ <strong>{summary["dropped"]} rows</strong> with missing values were dropped automatically.</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1: stat_card("Total Samples", f"{summary['rows']:,}", "card-blue")
with c2: stat_card("Number of Classes", summary["class_count"], "card-green")
with c3: stat_card("Missing Values", summary["missing"], "card-orange" if summary["missing"] > 0 else "card-blue")
with c4: stat_card("Rows Dropped", summary["dropped"], "card-red" if summary["dropped"] > 0 else "card-blue")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(f"**Classes detected:** &nbsp; `{'` &nbsp; `'.join(str(c) for c in summary['classes'])}`", unsafe_allow_html=True)

with st.expander("🔍 Preview Dataset (first 5 rows)", expanded=True):
    st.dataframe(df.head().style.set_properties(**{"background-color": "#f8fafc"}), use_container_width=True)


# ── Section 2: Training Performance ──────────────────────────────────────────

st.markdown('<div class="section-header section-training">🏋️ &nbsp; Training Performance</div>', unsafe_allow_html=True)

col_btn, col_tip = st.columns([1, 3])
with col_btn:
    label = "✅ Retrain Model" if "model" in st.session_state else "🚀 Train Model"
    train_clicked = st.button(label, use_container_width=True, type="primary")
with col_tip:
    if "model" not in st.session_state:
        st.markdown('<div class="info-box" style="margin:0">Model: <strong>Random Forest (100 trees)</strong> · Train/Test split: <strong>80/20</strong> · Epochs simulated: <strong>20</strong></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box" style="margin:0">✅ Model trained. Click <strong>Retrain</strong> to run again with fresh random state.</div>', unsafe_allow_html=True)

if train_clicked:
    try:
        X, y, feature_names, class_labels = preprocess(df, target_col)
        with st.spinner("⚙️ Training Random Forest Classifier..."):
            model, X_test, y_test = train_model(X, y)
            final_acc = float(model.score(X_test, y_test))
            history = simulate_history(final_acc, epochs=20)
            metrics = evaluate_model(model, X_test, y_test, class_labels)
        st.session_state.model = model
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.feature_names = feature_names
        st.session_state.class_labels = class_labels
        st.session_state.history = history
        st.session_state.metrics = metrics
        st.rerun()
    except Exception as e:
        st.error(f"Training failed: {e}")

if "history" in st.session_state:
    history = st.session_state.history
    final_epoch = history[-1]

    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1: stat_card("Final Accuracy", f"{final_epoch['accuracy']:.2%}", "card-green")
    with m2: stat_card("Final Loss", f"{final_epoch['loss']:.4f}", "card-red")
    with m3: stat_card("Epochs Trained", len(history), "card-indigo")

    st.markdown("<br>", unsafe_allow_html=True)
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(charts.accuracy_chart(history), use_container_width=True)
    with chart_col2:
        st.plotly_chart(charts.loss_chart(history), use_container_width=True)
else:
    st.markdown('<div class="info-box">Click <strong>Train Model</strong> above to start training. Results will appear here.</div>', unsafe_allow_html=True)


# ── Section 3: Model Results ──────────────────────────────────────────────────

st.markdown('<div class="section-header section-results">📋 &nbsp; Model Results</div>', unsafe_allow_html=True)

if "metrics" in st.session_state:
    metrics = st.session_state.metrics
    class_labels = st.session_state.class_labels

    bar_col, matrix_col = st.columns([1, 1])
    with bar_col:
        st.markdown("#### Evaluation Metrics")
        metric_bar("Accuracy",  metrics["accuracy"],  "#22c55e")
        metric_bar("Precision", metrics["precision"], "#3b82f6")
        metric_bar("Recall",    metrics["recall"],    "#8b5cf6")
        metric_bar("F1-Score",  metrics["f1"],        "#f59e0b")

    with matrix_col:
        st.plotly_chart(
            charts.confusion_matrix_chart(metrics["confusion_matrix"], [str(c) for c in class_labels]),
            use_container_width=True,
        )
else:
    st.markdown('<div class="info-box">Train a model first to see evaluation results here.</div>', unsafe_allow_html=True)


# ── Section 4: Prediction Panel ───────────────────────────────────────────────

st.markdown('<div class="section-header section-predict">🎯 &nbsp; Prediction Panel</div>', unsafe_allow_html=True)

if "model" not in st.session_state:
    st.markdown('<div class="info-box">Train a model first to use the prediction panel.</div>', unsafe_allow_html=True)
else:
    model = st.session_state.model
    feature_names = st.session_state.feature_names
    class_labels = st.session_state.class_labels

    st.markdown("**Enter feature values to get a prediction:**")
    input_cols = st.columns(min(len(feature_names), 4))
    feature_inputs = []
    for i, feat in enumerate(feature_names):
        val = input_cols[i % 4].number_input(
            feat, value=0.0, step=0.01, format="%.2f",
            label_visibility="visible",
        )
        feature_inputs.append(val)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🔮 Run Prediction", type="primary")

    if predict_clicked:
        result = predict_single(model, feature_inputs, feature_names, [str(c) for c in class_labels])
        conf_pct = result["confidence"] * 100
        bar_color = "#22c55e" if conf_pct >= 70 else "#f59e0b" if conf_pct >= 40 else "#ef4444"

        res_col, _ = st.columns([1, 1])
        with res_col:
            st.markdown(f"""
            <div class="predict-result">
                <div class="pred-label">Predicted Class</div>
                <div class="pred-class">{result['predicted_class']}</div>
                <div class="pred-confidence">Confidence: {conf_pct:.1f}%</div>
                <div style="margin-top:16px;background:rgba(255,255,255,0.2);border-radius:99px;height:8px;">
                    <div style="width:{conf_pct:.1f}%;background:white;height:8px;border-radius:99px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
