# Leakage check

Done on the training rows only (the test rows were not touched).

## Test 1: one feature at a time (5-fold ROC AUC)

| Feature | AUC alone |
|---|---|
| PageValues | 0.857 |
| ExitRates | 0.677 |
| ProductRelated_Duration | 0.651 |
| ProductRelated | 0.631 |
| TrafficType | 0.627 |
| BounceRates | 0.620 |
| Administrative | 0.619 |
| Month | 0.613 |
| Administrative_Duration | 0.591 |
| Informational | 0.558 |
| OperatingSystems | 0.555 |
| Informational_Duration | 0.547 |
| VisitorType | 0.547 |
| SpecialDay | 0.536 |
| Browser | 0.520 |
| Weekend | 0.515 |
| Region | 0.505 |

## Test 2: with and without PageValues

| Features | ROC AUC | f1_macro |
|---|---|---|
| all 17 | 0.927 | 0.800 |
| without PageValues | 0.766 | 0.541 |

## Decision

No feature was removed for leakage. Leakage was checked in two ways on the
training rows only: (1) each of the 17 features alone, where no single feature
reached 0.90 ROC AUC (the strongest was PageValues at 0.857); (2) all features
with and without PageValues.

PageValues is the one borderline feature. It is the average value of pages a
visitor saw before a purchase, so it is closely tied to the outcome and the
model depends on it strongly (AUC 0.927 with it, 0.766 without it). We keep it
in the main models because it is not a perfect predictor and it is available
for each session, but we report the results without it as a sensitivity check
and state the limitation in the report.
