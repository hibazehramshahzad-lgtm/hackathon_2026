# Synopsis - Sahulat Fraud Guard

**Problem.** Sahulat customers pay for home services, health visits, bills and tutoring through Raast, wallets, cards and cash.
About 1.2% of payments in the data pack are flagged as fraud, mostly charges far above the confirmed quote. Manual review of every
payment is impossible, and wrongly blocking honest customers hurts trust.

**Audience.** Sahulat's payment-operations / fraud analysts, and indirectly every customer who pays through the app.

**Approach.** Join payments with bookings and the service catalogue. Build features known at payment time (amount, quote,
amount/quote ratio, position inside the service's normal price range, method, channel, hour, lead time). Train a gradient-boosting
classifier with class weighting. Evaluate on the newest 20% of payments (time-based hold-out) using PR-AUC and precision@k.
A Flask web app scores a payment, shows reasons, saves every check in SQLite, logs all events and lets an analyst confirm cases.
Risk bands: LOW = approve, MEDIUM (>=0.30) = ask customer to verify, HIGH (>=0.70) = hold for analyst.

**Success criteria.** PR-AUC >= 0.80 and precision@10 >= 0.80 on held-out data; every input validated; history survives restart;
logs without personal data; 5+ documented tests passing.

**Result (honest).** PR-AUC 1.00 and precision@10 1.00 on the 10 fraud cases in the hold-out. However, a one-line rule
("amount > 1.2 x quote") also scores 1.00, because the synthetic fraud is generated that way. Without any price reference the
model drops to PR-AUC 0.20, which shows the limit of the data.
