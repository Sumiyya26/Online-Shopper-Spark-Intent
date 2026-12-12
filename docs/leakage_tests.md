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

WRITE YOUR DECISION HERE (see the lesson): which features were removed and why,
or that none was removed and how this was checked.
