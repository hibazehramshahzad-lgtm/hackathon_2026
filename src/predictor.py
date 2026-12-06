"""Validate one payment, score it with the trained model, return a decision."""
import joblib
import pandas as pd

from config import (CHANNELS, DATA_DIR, HIGH_THRESHOLD, MEDIUM_THRESHOLD, METHODS, MODEL_PATH)
from features import make_features
from log_setup import get_logger

log = get_logger("predictor")

SERVICES = pd.read_csv(DATA_DIR / "services.csv").set_index("service_id")
_bundle = None


class ValidationError(ValueError):
    """Raised when user input is missing or impossible."""


def _model():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
        log.info("model loaded from %s", MODEL_PATH.name)
    return _bundle["model"]


def validate(data: dict) -> dict:
    """Turn raw form values into a clean dict, or raise ValidationError with a clear message."""
    try:
        amount = float(data.get("amount_pkr", ""))
        quoted = float(data.get("quoted_price_pkr", ""))
        hour = int(data.get("paid_hour", ""))
        lead = float(data.get("lead_hours", ""))
    except (TypeError, ValueError):
        raise ValidationError("Amount, quoted price, hour and lead hours must be numbers.")
    if amount <= 0 or quoted <= 0:
        raise ValidationError("Amount and quoted price must be greater than zero.")
    if amount > 1_000_000 or quoted > 1_000_000:
        raise ValidationError("Amount above PKR 1,000,000 is out of range for Sahulat services.")
    if not 0 <= hour <= 23:
        raise ValidationError("Payment hour must be between 0 and 23.")
    if not 0 <= lead <= 720:
        raise ValidationError("Hours between booking and payment must be between 0 and 720.")
    service_id = data.get("service_id", "")
    if service_id not in SERVICES.index:
        raise ValidationError(f"Unknown service '{service_id}'.")
    method, channel = data.get("method"), data.get("channel")
    if method not in METHODS:
        raise ValidationError(f"Unknown payment method '{method}'.")
    if channel not in CHANNELS:
        raise ValidationError(f"Unknown channel '{channel}'.")
    return {"service_id": service_id, "amount_pkr": amount, "quoted_price_pkr": quoted,
            "method": method, "channel": channel, "paid_hour": hour, "lead_hours": lead,
            "booking_ref": (data.get("booking_ref") or "").strip()[:20]}


def score_payment(clean: dict) -> dict:
    """Return fraud probability, risk level, decision and plain-language reasons."""
    raw = pd.DataFrame([{**clean, "service_max_price_pkr": SERVICES.loc[clean["service_id"], "max_price_pkr"]}])
    prob = float(_model().predict_proba(make_features(raw))[:, 1][0])

    if prob >= HIGH_THRESHOLD:
        risk, decision = "HIGH", "HOLD - send to fraud analyst"
    elif prob >= MEDIUM_THRESHOLD:
        risk, decision = "MEDIUM", "REVIEW - ask customer to verify"
    else:
        risk, decision = "LOW", "APPROVE"

    ratio = clean["amount_pkr"] / clean["quoted_price_pkr"]
    reasons = []
    if ratio > 1.2:
        reasons.append(f"Charged {ratio:.1f}x the quoted price (policy: never above the confirmed quote).")
    if clean["amount_pkr"] > SERVICES.loc[clean["service_id"], "max_price_pkr"]:
        reasons.append("Amount is above the normal maximum price for this service.")
    if not reasons:
        reasons.append("Amount matches the quote and the service's normal price range.")

    log.info("scored ref=%s service=%s amount=%.0f ratio=%.2f prob=%.3f risk=%s",
             clean["booking_ref"] or "-", clean["service_id"], clean["amount_pkr"], ratio, prob, risk)
    return {"fraud_probability": round(prob, 4), "risk": risk, "decision": decision,
            "ratio": round(ratio, 2), "reasons": reasons}
