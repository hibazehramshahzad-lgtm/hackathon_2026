"""Streamlit version of Sahulat Fraud Guard.
Run locally:  streamlit run streamlit_app.py
It reuses the same validation, model and SQLite code as the Flask app (src/)."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for folder in ("data", "models", "logs", "docs"):
    (ROOT / folder).mkdir(exist_ok=True)

import db  # noqa: E402
import predictor  # noqa: E402
from config import CHANNELS, LOG_PATH, METHODS, METRICS_PATH  # noqa: E402
from log_setup import get_logger  # noqa: E402
from predictor import SERVICES, ValidationError, score_payment, validate  # noqa: E402

log = get_logger("streamlit")
st.set_page_config(page_title="Sahulat Fraud Guard", page_icon="🛡️", layout="centered")


@st.cache_resource
def prepare():
    """Create the database table. Train the model if the saved one is missing or cannot be loaded."""
    db.init_db()
    try:
        predictor._model()
    except Exception as e:  # e.g. model file missing or made by a different library version
        log.warning("saved model unusable (%s) - training a new one", e)
        import train
        train.main()
        predictor._bundle = None
        predictor._model()
    return True


EXAMPLES = {
    "normal": {"ref": "DEMO-OK", "service": "S003", "quote": "1500", "amount": "1500",
               "method": "JazzCash", "channel": "App", "hour": "14", "lead": "20"},
    "fraud": {"ref": "DEMO-FRAUD", "service": "S003", "quote": "1500", "amount": "7500",
              "method": "Raast", "channel": "AI Assistant", "hour": "3", "lead": "5"},
}
DEFAULTS = {"ref": "", "service": "S003", "quote": "", "amount": "", "method": METHODS[0],
            "channel": CHANNELS[0], "hour": "12", "lead": "12", "result": None, "error": None}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value
    st.session_state.result = None
    st.session_state.error = None


def check_payment():
    ss = st.session_state
    raw = {"booking_ref": ss.ref, "service_id": ss.service, "quoted_price_pkr": ss.quote,
           "amount_pkr": ss.amount, "method": ss.method, "channel": ss.channel,
           "paid_hour": ss.hour, "lead_hours": ss.lead}
    try:
        clean = validate(raw)
        result = score_payment(clean)
        result["saved_id"] = db.save_prediction(clean, result)
        ss.result, ss.error = result, None
    except ValidationError as e:
        ss.result, ss.error = None, str(e)
        log.warning("validation failed: %s", e)
    except Exception as e:
        log.exception("unhandled error: %s", e)
        ss.result, ss.error = None, "Something went wrong. It has been logged."


st.title("🛡️ Sahulat Fraud Guard")
st.caption("Payment fraud detection for Sahulat. Every check is saved and logged.")
prepare()

tab_check, tab_hist, tab_metrics, tab_logs = st.tabs(["Check payment", "History", "Model metrics", "Logs"])

with tab_check:
    c1, c2 = st.columns(2)
    c1.button("Load normal example", on_click=load_example, args=("normal",))
    c2.button("Load suspicious example", on_click=load_example, args=("fraud",))
    st.text_input("Booking reference (optional)", key="ref", max_chars=20)
    st.selectbox("Service", list(SERVICES.index), key="service",
                 format_func=lambda s: f"{SERVICES.loc[s, 'service_name']} ({SERVICES.loc[s, 'category']})")
    a, b = st.columns(2)
    a.text_input("Quoted price (PKR)", key="quote")
    b.text_input("Amount charged (PKR)", key="amount")
    a.selectbox("Payment method", METHODS, key="method")
    b.selectbox("Booking channel", CHANNELS, key="channel")
    a.text_input("Hour of payment (0-23)", key="hour")
    b.text_input("Hours since booking", key="lead")
    st.button("Check payment", type="primary", on_click=check_payment)

    if st.session_state.error:
        st.error(f"Input problem: {st.session_state.error}")
    res = st.session_state.result
    if res:
        message = (f"**{res['risk']} RISK** - fraud probability {res['fraud_probability'] * 100:.1f}%  \n"
                   f"Decision: {res['decision']}  \nCharged vs quote: {res['ratio']}x")
        {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[res["risk"]](message)
        st.write("**Why:**")
        for reason in res["reasons"]:
            st.write("- " + reason)
        st.caption(f"Saved as record #{res['saved_id']}.")

with tab_hist:
    rows = db.recent(50)
    st.subheader(f"Prediction history ({db.count()} saved)")
    if not rows:
        st.info("No checks yet.")
    else:
        df = pd.DataFrame(rows)[["id", "created_at", "booking_ref", "service_id", "quoted_price_pkr",
                                 "amount_pkr", "fraud_probability", "risk", "analyst_label"]]
        st.dataframe(df, hide_index=True)
        open_ids = [r["id"] for r in rows if not r["analyst_label"]]
        if open_ids:
            st.write("**Analyst review (human-in-the-loop)**")
            pick = st.selectbox("Record", open_ids)
            label = st.radio("Verdict", ["fraud", "legit"], horizontal=True)
            if st.button("Save verdict"):
                db.set_label(int(pick), label)
                st.rerun()

with tab_metrics:
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        sp = m["split"]
        st.write(f"Trained on {sp['train_rows']} older payments ({sp['train_fraud']} fraud). Tested on the newest "
                 f"{sp['test_rows']} ({sp['test_fraud']} fraud). 5-fold CV PR-AUC: {m['cv_pr_auc_mean']}.")
        table = pd.DataFrame(m["results"])[["model", "pr_auc", "roc_auc", "precision_at_10", "precision@0.5", "recall@0.5"]]
        st.dataframe(table, hide_index=True)
        st.caption("Honest note: in this synthetic data fraud is mostly 'charged far more than the quote', so a simple "
                   "rule also scores perfectly. The model matters when that signal is weaker (Ablation B).")
        chart = METRICS_PATH.parent.parent / "docs" / "pr_curve.png"
        if chart.exists():
            st.image(str(chart))
    else:
        st.info("No metrics yet. Run python src/train.py.")

with tab_logs:
    st.caption("Latest 60 log lines, newest first. No personal data is logged.")
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-60:] if LOG_PATH.exists() else []
    st.code("\n".join(reversed(lines)) or "No log lines yet.", language=None)
