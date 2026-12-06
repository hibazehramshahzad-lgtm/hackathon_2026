# Test cases (13, all run with `python -m pytest tests -v`)

| # | Type | Test | Expected | Observed |
|---|---|---|---|---|
| 1 | Normal | Amount = quote (PKR 1500, plumber) | LOW risk, APPROVE | PASS |
| 2 | Normal | Charged 5x the quote (7500 vs 1500) | HIGH risk, probability > 0.7 | PASS |
| 3 | Invalid | Negative amount (-500) | Rejected with message | PASS |
| 4 | Invalid | Amount typed as text ("1500 PKR") | Rejected with message | PASS |
| 5 | Invalid | Unknown payment method / unknown service | Rejected | PASS |
| 6 | Edge | Tiny mobile top-up (PKR 100 = quote) | LOW risk | PASS |
| 7 | Edge | Amount far above service maximum (9000 vs 1000 top-up) | HIGH risk | PASS |
| 8 | Invalid | Payment hour 24 | Rejected | PASS |
| 9 | Edge | Huge amount (99,999,999) | Rejected as out of range | PASS |
| 10 | Storage | Save record, analyst sets label, invalid label refused | Saved, label updated, "banana" refused | PASS |
| 11 | Storage | Save in one Python process, read in a NEW process (restart) | Record still there (count = 1) | PASS |
| 12 | UI | Open /, /history, /metrics; post negative amount | 200 pages; error text shown | PASS |
| 13 | Privacy | Log file contains no emails / phone | No personal data | PASS |

Result: 13 / 13 passed.
