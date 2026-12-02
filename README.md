# Tata Play Copilot

## Data Cleaning

| Rule | Table | Values or rows changed |
|---|---|---|
| Removed exact duplicate rows | subscribers | 15 removed (2,415 to 2,400) |
| Removed exact duplicate rows | recharges | 60 removed (13,055 to 12,995) |
| Standardised city spellings to 7 canonical cities | subscribers | 22 spellings to 7 cities |
| Standardised auto_renew to Yes/No | subscribers | 6 spellings to 2 values |
| Set impossible ages (outside 10 to 100) to missing | subscribers | 6 values |
| Removed recharges with unknown subscriber_id | recharges | 10 removed (12,995 to 12,985) |
| Standardised status to lowercase | recharges | 6 spellings to 3 values |
| Rebuilt non-numeric amount_inr from the subscriber's monthly_recharge_inr | recharges | 364 values |
| Parsed recharge_date as dates | recharges | all rows |

Of the 366 non-numeric `amount_inr` values, 2 belonged to orphan subscribers that were removed first, so 364 were rebuilt.
## Part A: Store and query

### Q1: Revenue by plan (successful recharges)

| plan_name | revenue | avg_amount | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby on Premium gives the same sum (1,471,199) and mean (860.35).

### Q2: Subscribers who never recharged successfully

76 subscribers, 68 of whom have tenure_months = 0. A LEFT JOIN keeps them, while an INNER JOIN would silently drop them, because they have no successful recharge row to match.

### Q3: Ranking within a city

Subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. ROW_NUMBER() = 1 is exactly 1 per city.

To find the top spender per city, use `ROW_NUMBER()`. `RANK()` and `DENSE_RANK()` return several rows per city when totals tie, which would give a wrong list.

### Q4: Running total for TP00010

5 successful recharges, with the running total ending at 2,490.

### Missing values

No missing value was filled in Part A. Imputation belongs in the Part B pipeline, after the train/test split, so that test rows cannot affect the fill values.
## Part B: Churn Prediction

### Framing
| Question | Answer |
|---|---|
| Decision the prediction drives | Which subscribers get a retention offer before April 2026 |
| Who acts, and what they do differently | The retention desk contacts and offers deals to flagged subscribers, and doesn't contact the rest |
| Target column | `churned` |
| Number, category or absent | Category (binary: 1 = cancels, 0 = stays), so this is classification |
| Cost of a wrong prediction | Missed churner: INR 1,200. Needless offer: INR 300 |

Class balance: 514 of 2,400 subscribers churn (21.42%).

### Split
The training set fits the models and preprocessing. The validation set compares models and chooses thresholds. The test set is used only once, at the end, to report the selected model's result.

### Leakage
`closure_request_logged` and `next_cycle_recharge_inr` are only known after the customer has decided to leave, so they don't exist at prediction time. The leaky model's F1 of 0.961 comes from columns that record the outcome, so it is reading the answer rather than predicting it. Without them, F1 falls to about 0.51.

### Preprocessing
The scaler's tenure mean (22.65) differs from the full-data mean (22.46) because it is learned from the 1,440 training rows only, which keeps validation and test rows out of preprocessing.
### Baseline, simple models and overfitting
Validation set results (churn class):

| Model | Train acc | Val acc | Precision | Recall | Val F1 |
|---|---|---|---|---|---|
| Majority class (always stays) | - | 0.785 | - | - | 0.000 |
| Logistic regression | - | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision tree (unrestricted) | 1.000 | - | - | - | 0.459 |
| Random forest (default) | 1.000 | - | - | - | 0.509 |

Decision tree depth sweep:

| max_depth | Train acc | Val F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.502 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.461 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps rising with depth while validation F1 peaks at depth 6 and then falls, so the widening gap shows the tree is memorising training rows instead of learning patterns that carry over to new subscribers. A greedy tree picks the best split at each node with no look-ahead and keeps splitting until the leaves are nearly pure, so deep down it fits noise in tiny groups of rows.
### Cross-validated tuning
Grid searches used 5-fold stratified cross-validation on the training rows only. The validation and test sets were not used for tuning.

| Model | Grid | Best parameters | Mean CV F1 (std) |
|---|---|---|---|
| Logistic regression | C in {0.01, 0.1, 1, 10, 100} (5 combinations, 25 fits) | C = 100 | 0.507 (0.035) |
| Random forest | n_estimators in {50, 100, 150}, max_depth in {3, 4, 5, 6, 8}, max_features in {3, 4, 5} (45 combinations, 225 fits) | max_depth = 8, max_features = 5, n_estimators = 100 | 0.434 (0.060) |

Cross-validation averages over five different slices of the training data, so the score is less dependent on one lucky or unlucky split. The forest's larger standard deviation shows its score varies more between folds.
