"""Flask web UI.   Run:  python src/app.py   then open http://127.0.0.1:5000"""
import json
import sys
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db  # noqa: E402
from config import CHANNELS, LOG_PATH, METHODS, METRICS_PATH, ROOT  # noqa: E402
from log_setup import get_logger  # noqa: E402
from predictor import SERVICES, ValidationError, score_payment, validate  # noqa: E402

app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "docs"),
            static_url_path="/docs")
log = get_logger("app")
db.init_db()

SERVICE_LIST = [(sid, f"{r.service_name} ({r.category})") for sid, r in SERVICES.iterrows()]
EXAMPLES = {   # one-click demo inputs
    "normal": {"service_id": "S003", "amount_pkr": "1500", "quoted_price_pkr": "1500", "method": "JazzCash",
               "channel": "App", "paid_hour": "14", "lead_hours": "20", "booking_ref": "DEMO-OK"},
    "fraud": {"service_id": "S003", "amount_pkr": "7500", "quoted_price_pkr": "1500", "method": "Raast",
              "channel": "AI Assistant", "paid_hour": "3", "lead_hours": "5", "booking_ref": "DEMO-FRAUD"},
}


def form_context(**extra):
    return dict(services=SERVICE_LIST, methods=METHODS, channels=CHANNELS, total=db.count(), **extra)


@app.route("/", methods=["GET", "POST"])
def index():
    values = EXAMPLES.get(request.args.get("example"), {})
    result = error = None
    if request.method == "POST":
        values = request.form.to_dict()
        try:
            clean = validate(values)
            result = score_payment(clean)
            result["saved_id"] = db.save_prediction(clean, result)
        except ValidationError as e:
            error = str(e)
            log.warning("validation failed: %s", e)
    return render_template("index.html", **form_context(values=values, result=result, error=error))


@app.route("/history")
def history():
    return render_template("history.html", rows=db.recent(50), total=db.count())


@app.route("/review/<int:pred_id>", methods=["POST"])
def review(pred_id):
    db.set_label(pred_id, request.form.get("label", ""))
    return redirect(url_for("history"))


@app.route("/logs")
def logs():
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-60:] if LOG_PATH.exists() else []
    return render_template("logs.html", lines=reversed(lines))


@app.route("/metrics")
def metrics():
    data = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    return render_template("metrics.html", m=data)


@app.errorhandler(Exception)
def on_error(e):
    log.exception("unhandled error: %s", e)
    return render_template("index.html", **form_context(values={}, result=None,
                           error="Something went wrong. It has been logged.")), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
