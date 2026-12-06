# Sahulat Fraud Guard (FemHack 2026, AI&DS Final, Option 2: payment fraud detection)

A small complete AI product: score a Sahulat payment for fraud risk, explain why, save history, log everything.

## Run it
```bash
pip install -r requirements.txt
python src/train.py          # trains model, writes models/ and docs/pr_curve.png
streamlit run streamlit_app.py  # open the dashboard in your browser
python -m pytest tests -v    # 13 tests
```
Dashboard sections: **Overview** (payment trends, fraud rates and high-risk payments), **Check a payment** (model score saved to SQLite),
**Prediction history** and **Model insights**. The original Flask UI is still available with `python src/app.py` at
`http://127.0.0.1:5000`.

## Files
| File | Purpose |
|---|---|
| `src/features.py` | Feature engineering, same function for training and live scoring |
| `src/train.py` | Time-based split, 5 models compared, metrics, saves the model |
| `src/predictor.py` | Input validation, scoring, risk band, plain-language reasons |
| `src/db.py` | SQLite storage (no personal data) |
| `streamlit_app.py` | Streamlit dashboard |
| `src/app.py`, `templates/` | Optional Flask web UI |
| `src/log_setup.py` | Logging to `logs/app.log` and console |
| `tests/test_cases.py` | 13 pytest cases |
| `docs/` | Architecture diagram, test table, synopsis, log sample, screenshots |

## Architecture
See `docs/architecture.png` (source `docs/architecture.mmd`).

## Evaluation (hold-out = newest 20% of payments, 1018 rows, 10 fraud)
| Model | PR-AUC | Precision@10 |
|---|---|---|
| Rule: amount > 1.2 x quote | 1.00 | 1.00 |
| Baseline: logistic regression, amount only | 0.29 | 0.20 |
| **Main: gradient boosting, all features** | **1.00** | **1.00** |
| Ablation A: no quote features (still has service price range) | 1.00 | 1.00 |
| Ablation B: no price reference at all | 0.20 | 0.20 |

5-fold stratified CV PR-AUC of the main model: 1.00 (+/- 0.00).

## Known problems and honest notes
- The fraud label in this synthetic pack is almost entirely "charged 3-8x the quote". That is why a simple rule matches the ML model.
  We kept the ML model because it also uses method, channel, time and service price range and generalises when the quote is
  missing (Ablation A), but we do not claim ML beats a rule on this data.
- Only 59 fraud cases (10 in the test set), so metrics are statistically fragile.
- The model was trained once on the data pack; no drift monitoring.
- Streamlit is the primary dashboard; Flask remains available as an optional UI.
- Risk thresholds (0.30 / 0.70) are chosen by judgement, not tuned.

## AI tools declared
Claude (Anthropic) was used as a coding assistant to help write and test this code. All code was reviewed by the author, who can explain it.
Data: only the synthetic Sahulat Data Pack. No API keys or passwords are in the repo.
