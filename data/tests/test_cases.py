"""Automated test cases (pytest).  Run:  python -m pytest tests -v
Covers normal, invalid and edge cases plus the 'records survive a restart' proof."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
os.environ["SAHULAT_DB"] = str(ROOT / "data" / "test_sahulat.db")   # never touch the real DB

import db  # noqa: E402
from predictor import ValidationError, score_payment, validate  # noqa: E402

BASE = {"service_id": "S003", "amount_pkr": "1500", "quoted_price_pkr": "1500", "method": "JazzCash",
        "channel": "App", "paid_hour": "14", "lead_hours": "20", "booking_ref": "T"}


@pytest.fixture(autouse=True)
def fresh_db():
    Path(os.environ["SAHULAT_DB"]).unlink(missing_ok=True)
    db.init_db()
    yield
    Path(os.environ["SAHULAT_DB"]).unlink(missing_ok=True)


def run(**changes):
    return score_payment(validate({**BASE, **changes}))


# --- Normal ---------------------------------------------------------------
def test_1_normal_payment_is_low_risk():
    r = run()
    assert r["risk"] == "LOW" and r["decision"] == "APPROVE"

def test_2_overcharge_5x_is_high_risk():
    r = run(amount_pkr="7500")
    assert r["risk"] == "HIGH" and r["fraud_probability"] > 0.7

# --- Invalid input --------------------------------------------------------
def test_3_negative_amount_rejected():
    with pytest.raises(ValidationError):
        validate({**BASE, "amount_pkr": "-500"})

def test_4_non_numeric_amount_rejected():
    with pytest.raises(ValidationError):
        validate({**BASE, "amount_pkr": "1500 PKR"})

def test_5_unknown_method_and_service_rejected():
    with pytest.raises(ValidationError):
        validate({**BASE, "method": "Bitcoin"})
    with pytest.raises(ValidationError):
        validate({**BASE, "service_id": "S999"})

# --- Edge cases -----------------------------------------------------------
def test_6_tiny_amount_mobile_topup_is_low():
    r = run(service_id="S012", amount_pkr="100", quoted_price_pkr="100")
    assert r["risk"] == "LOW"

def test_7_amount_far_above_service_max_is_high():
    r = run(service_id="S012", amount_pkr="9000", quoted_price_pkr="1000")
    assert r["risk"] == "HIGH"

def test_8_hour_out_of_range_rejected():
    with pytest.raises(ValidationError):
        validate({**BASE, "paid_hour": "24"})

def test_9_huge_amount_rejected():
    with pytest.raises(ValidationError):
        validate({**BASE, "amount_pkr": "99999999"})

# --- Storage --------------------------------------------------------------
def test_10_record_saved_and_label_updated():
    clean = validate(BASE)
    pid = db.save_prediction(clean, score_payment(clean))
    assert db.count() == 1
    assert db.set_label(pid, "legit") and not db.set_label(pid, "banana")
    assert db.recent()[0]["analyst_label"] == "legit"

def test_11_records_survive_app_restart():
    """Save in one Python process, read in a brand-new process."""
    code_write = ("import sys; sys.path.insert(0,'src'); import db; from predictor import *;"
                  "c=validate(%r); db.init_db(); db.save_prediction(c, score_payment(c))" % BASE)
    code_read = "import sys; sys.path.insert(0,'src'); import db; print(db.count())"
    env = {**os.environ}
    subprocess.run([sys.executable, "-c", code_write], cwd=ROOT, env=env, check=True, capture_output=True)
    out = subprocess.run([sys.executable, "-c", code_read], cwd=ROOT, env=env, check=True,
                         capture_output=True, text=True).stdout.strip()
    assert out == "1"

# --- UI / privacy ---------------------------------------------------------
def test_12_ui_pages_and_error_message():
    from app import app
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.get("/history").status_code == 200
    assert c.get("/metrics").status_code == 200
    r = c.post("/", data={**BASE, "amount_pkr": "-1"})
    assert b"greater than zero" in r.data

def test_13_logs_contain_no_personal_data():
    run()
    log = (ROOT / "logs" / "app.log").read_text(encoding="utf-8").lower()
    assert "@example.pk" not in log and "phone" not in log
