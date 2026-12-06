"""Streamlit dashboard for Sahulat Fraud Guard. Run with: streamlit run streamlit_app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import db  # noqa: E402
from config import CHANNELS, DATA_DIR, HIGH_THRESHOLD, MEDIUM_THRESHOLD, METHODS, METRICS_PATH  # noqa: E402
from features import load_training_frame, make_features  # noqa: E402
from predictor import SERVICES, ValidationError, score_payment, validate  # noqa: E402

st.set_page_config(page_title="Sahulat Fraud Guard", page_icon="🛡️", layout="wide")
db.init_db()

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #101d2e; border: 1px solid #253a52; padding: 16px;
        border-radius: 12px;
    }
    div[data-testid="stForm"] {border: 1px solid #253a52; border-radius: 12px; padding: 20px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading payment data...")
def load_dashboard_data():
    frame = load_training_frame(DATA_DIR)
    frame["fraud_probability"] = _model_probabilities(frame)
    frame["amount_ratio"] = frame["amount_pkr"] / frame["quoted_price_pkr"].replace(0, 1)
    frame["risk"] = pd.cut(
        frame["fraud_probability"],
        bins=[-0.001, MEDIUM_THRESHOLD, HIGH_THRESHOLD, 1.001],
        labels=["LOW", "MEDIUM", "HIGH"],
    ).astype(str)
    service_names = SERVICES["service_name"].to_dict()
    frame["service_name"] = frame["service_id"].map(service_names)
    frame["paid_date"] = frame["paid_at"].dt.floor("D")
    return frame


def _model_probabilities(frame):
    bundle_path = ROOT / "models" / "fraud_model.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError("Trained model missing. Run `python src/train.py` first.")
    import joblib

    bundle = joblib.load(bundle_path)
    return bundle["model"].predict_proba(make_features(frame))[:, 1]


def money(value):
    return f"PKR {value:,.0f}"


def filtered_data(frame):
    st.sidebar.header("Filters")
    periods = ["All time", "Last 90 days", "Last 30 days"]
    period = st.sidebar.selectbox("Payment period", periods)
    status = st.sidebar.selectbox("Actual label", ["All", "Fraud", "Legitimate"])
    methods = st.sidebar.multiselect("Payment method", sorted(frame["method"].dropna().unique()))

    filtered = frame.copy()
    if period != "All time":
        days = 30 if period == "Last 30 days" else 90
        latest = filtered["paid_at"].max()
        filtered = filtered[filtered["paid_at"] >= latest - pd.Timedelta(days=days)]
    if status == "Fraud":
        filtered = filtered[filtered["is_flagged_fraud"] == 1]
    elif status == "Legitimate":
        filtered = filtered[filtered["is_flagged_fraud"] == 0]
    if methods:
        filtered = filtered[filtered["method"].isin(methods)]
    return filtered


def show_overview(frame):
    st.title("🛡️ Sahulat Fraud Guard")
    st.caption("Payment fraud monitoring · model-assisted review · Sahulat synthetic data pack")
    data = filtered_data(frame)
    if data.empty:
        st.info("No payments match these filters.")
        return

    fraud_count = int(data["is_flagged_fraud"].sum())
    fraud_rate = 100 * fraud_count / len(data)
    high_risk_count = int((data["risk"] == "HIGH").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Payments analyzed", f"{len(data):,}")
    c2.metric("Flagged fraud", f"{fraud_count:,}", f"{fraud_rate:.2f}% of filtered payments")
    c3.metric("Total payment volume", money(data["amount_pkr"].sum()))
    c4.metric("High-risk model scores", f"{high_risk_count:,}")

    st.divider()
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("Payment activity")
        daily = data.groupby("paid_date").agg(
            Payments=("payment_id", "count"),
            Fraud=("is_flagged_fraud", "sum"),
        )
        st.line_chart(daily, width="stretch")
    with right:
        st.subheader("Fraud by payment method")
        by_method = data.groupby("method").agg(
            Fraud=("is_flagged_fraud", "sum"),
            Payments=("payment_id", "count"),
        )
        by_method["Fraud rate (%)"] = (100 * by_method["Fraud"] / by_method["Payments"]).round(2)
        st.bar_chart(by_method[["Fraud rate (%)"]], width="stretch")

    st.subheader("Highest-risk payments")
    display = data.nlargest(10, "fraud_probability")[
        ["payment_id", "paid_at", "service_name", "method", "amount_pkr", "quoted_price_pkr",
         "fraud_probability", "risk", "is_flagged_fraud"]
    ].copy()
    display["fraud_probability"] = (display["fraud_probability"] * 100).round(1).astype(str) + "%"
    display = display.rename(columns={
        "payment_id": "Payment", "paid_at": "Paid at", "service_name": "Service",
        "method": "Method", "amount_pkr": "Charged (PKR)", "quoted_price_pkr": "Quote (PKR)",
        "fraud_probability": "Model fraud score", "risk": "Model risk",
        "is_flagged_fraud": "Actual fraud label",
    })
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption("Model scores are risk estimates, not proof of fraud. Actual labels come from the supplied dataset.")


def show_scorer():
    st.title("Check a payment")
    st.write("Enter payment details to score risk with the saved model. Each submitted check is saved to local SQLite history.")
    service_ids = list(SERVICES.index)
    service_id = st.selectbox(
        "Service", service_ids,
        format_func=lambda sid: f"{SERVICES.loc[sid, 'service_name']} · {SERVICES.loc[sid, 'category']}",
    )
    with st.form("payment_form"):
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Amount charged (PKR)", min_value=1.0, max_value=1_000_000.0, value=1500.0, step=100.0)
            quote = st.number_input("Quoted price (PKR)", min_value=1.0, max_value=1_000_000.0, value=1500.0, step=100.0)
            method = st.selectbox("Payment method", METHODS)
            booking_ref = st.text_input("Booking reference (optional)", max_chars=20)
        with col2:
            channel = st.selectbox("Booking channel", CHANNELS)
            paid_hour = st.number_input("Payment hour", min_value=0, max_value=23, value=14, step=1)
            lead_hours = st.number_input("Hours between booking and payment", min_value=0.0, max_value=720.0, value=20.0, step=1.0)
        submitted = st.form_submit_button("Analyze payment", type="primary", width="stretch")

    if submitted:
        values = {
            "service_id": service_id, "amount_pkr": amount, "quoted_price_pkr": quote,
            "method": method, "channel": channel, "paid_hour": paid_hour,
            "lead_hours": lead_hours, "booking_ref": booking_ref,
        }
        try:
            clean = validate(values)
        except ValidationError as error:
            st.error(str(error))
            return
        result = score_payment(clean)
        saved_id = db.save_prediction(clean, result)
        st.session_state["latest_result"] = {**result, "saved_id": saved_id}

    result = st.session_state.get("latest_result")
    if result:
        st.divider()
        st.subheader("Analysis result")
        a, b, c = st.columns(3)
        a.metric("Fraud probability", f"{result['fraud_probability'] * 100:.1f}%")
        b.metric("Risk level", result["risk"])
        c.metric("Recommended decision", result["decision"])
        for reason in result["reasons"]:
            st.write(f"- {reason}")
        st.caption(f"Saved as prediction #{result['saved_id']}.")


def show_history():
    st.title("Prediction history")
    rows = db.recent(500)
    if not rows:
        st.info("No analyzed payments saved yet. Use Check a payment to create the first record.")
        return
    data = pd.DataFrame(rows)
    data["fraud_probability"] = (100 * data["fraud_probability"]).round(1)
    data = data.rename(columns={
        "id": "Prediction #", "created_at": "Checked at", "booking_ref": "Booking ref",
        "service_id": "Service ID", "amount_pkr": "Charged (PKR)",
        "quoted_price_pkr": "Quote (PKR)", "fraud_probability": "Fraud score (%)",
        "risk": "Risk", "decision": "Decision", "analyst_label": "Analyst label",
    })
    columns = ["Prediction #", "Checked at", "Booking ref", "Service ID", "Charged (PKR)",
               "Quote (PKR)", "Fraud score (%)", "Risk", "Decision", "Analyst label"]
    st.dataframe(data[columns], hide_index=True, width="stretch")
    st.caption("Showing up to the 500 most recent checks stored in data/sahulat.db.")


def show_model_insights():
    st.title("Model insights")
    if not METRICS_PATH.exists():
        st.warning("Model metrics not found. Run `python src/train.py` first.")
        return
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    split = metrics["split"]
    st.caption(
        f"Time-based evaluation: trained on {split['train_rows']:,} payments "
        f"({split['train_fraud']} fraud); tested on {split['test_rows']:,} newer payments "
        f"({split['test_fraud']} fraud)."
    )
    m1, m2 = st.columns(2)
    m1.metric("5-fold CV PR-AUC", f"{metrics['cv_pr_auc_mean']:.3f} ± {metrics['cv_pr_auc_std']:.3f}")
    m2.metric("High-risk threshold", f"{HIGH_THRESHOLD:.0%}", f"Review threshold: {MEDIUM_THRESHOLD:.0%}")
    results = pd.DataFrame(metrics["results"]).rename(columns={
        "model": "Model", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
        "precision_at_10": "Precision@10", "precision@0.5": "Precision@0.5",
        "recall@0.5": "Recall@0.5",
    })
    st.subheader("Held-out evaluation")
    st.dataframe(results, hide_index=True, width="stretch")

    curve = ROOT / "docs" / "pr_curve.png"
    if curve.exists():
        st.subheader("Precision-recall curve")
        st.image(str(curve), width="stretch")
    if metrics.get("top_features"):
        st.subheader("Feature importance")
        importance = pd.DataFrame(metrics["top_features"], columns=["Feature", "Importance"]).set_index("Feature")
        st.bar_chart(importance, width="stretch")
    st.info(
        "Honest note: this synthetic dataset's fraud labels mostly represent charges far above the quote. "
        "There are few fraud examples, so evaluation metrics are statistically fragile; a high model score "
        "should trigger review, not be treated as proof."
    )


with st.sidebar:
    st.title("🛡️ Sahulat Guard")
    page = st.radio("Navigation", ["Overview", "Check a payment", "Prediction history", "Model insights"])

if page == "Check a payment":
    show_scorer()
elif page == "Prediction history":
    show_history()
elif page == "Model insights":
    show_model_insights()
else:
    show_overview(load_dashboard_data())
