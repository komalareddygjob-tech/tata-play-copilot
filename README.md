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

## Overview

Tata Play loses a share of its satellite TV and broadband subscribers every month, and the retention desk has no reliable way to see who is about to cancel or how much revenue each at-risk subscriber represents. This repository is a Subscriber Retention & Support Copilot built on synthetic data. It cleans the raw exports into a SQLite database (Part A), predicts April 2026 cancellations (Part B), segments subscribers and ranks revenue at risk (Part C), and runs language-model tools for ticket classification, ticket extraction, policy questions and retention briefs (Part D).

## Reproduce

Requirements: Python 3.11, SQLite 3.25 or newer.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
```

The last line printed by `generate_data.py` must be:

```
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

Then run the scripts in this order:

```bash
python audit.py
python clean.py
python load_db.py
python part_b_1.py
python part_b_2.py
python part_b_3.py
python part_b_4.py
python part_b_5.py
python part_c_1.py
python part_c_2.py
python llm_demo.py
python ticket_classifier.py
python ticket_extractor.py
```

Part D Tasks 3 to 5 add further scripts; their commands are listed in the Part D section below.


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
Leakage experiment (RandomForest, n_estimators=100, random_state=42, validation set, default 0.5 threshold):

| Features | Accuracy | Churn F1 |
|---|---|---|
| With `closure_request_logged` and `next_cycle_recharge_inr` | 0.983 | 0.961 |
| Without them (used in the model) | 0.823 | 0.509 |


### Preprocessing

One `ColumnTransformer` handles all features: numeric columns get median imputation then standard scaling, and categorical columns get most-frequent imputation then one-hot encoding (`handle_unknown="ignore"`). It was fitted on the 1,440 training rows only, and every model is a pipeline that contains it.

- Output columns after encoding: 31
- Median age learned by the imputer: 38.0
- Mean of `tenure_months` learned by the scaler: 22.65, against a full-data mean of 22.46. The scaler saw only training rows, so the two differ; the gap shows that the full-data figure would have used validation and test rows.
- Missing values after the transform: none in the training or validation sets.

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
### Threshold choice and test result
Thresholds from 0.10 to 0.90 in steps of 0.05 were tried on the validation set. The cheapest threshold for each model was:

| Model | Validation threshold | Validation cost (INR) |
|---|---|---|
| Logistic regression (C = 100) | 0.20 | 56,400 |
| Random forest (max_depth 8, max_features 5, 100 trees) | 0.30 | 51,900 |

The random forest had the lower validation cost, so it was selected. The test set was then used once, with both thresholds fixed:

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) | Cost as % of no action |
|---|---|---|---|---|---|---|---|---|---|---|
| Random forest | 0.30 | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | 54,600 | 44% |
| Logistic regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41% |

Reference policies on the test set: no action costs INR 123,600 (103 churners × 1,200), and offering everybody costs INR 113,100 (377 non-churners × 300).

The selected random forest meets all three test bars: cost INR 54,600 is below the limit of INR 74,160 (60% of no action), recall 0.718 is at least 0.55, and F1 0.609 is at least 0.50.

**Why the random forest:** It had the lower validation cost (INR 51,900 against INR 56,400), and that choice was made on validation only, before the test set was used. It also clears all three test bars. The logistic regression would have been INR 3,600 cheaper on the test set, but choosing it for that reason would mean selecting on the test set. The logistic regression is easier to explain, because each coefficient gives a direction the retention desk can act on, while the forest gives only importance rankings, so its findings should be shown alongside the coefficients.


### Feature readings
Random forest importances (top five) and logistic regression coefficients. Coefficients are per one standard deviation change, because the features are scaled.

| Feature | Random forest importance | Logistic regression coefficient | Business reading |
|---|---|---|---|
| num__support_calls_90d | 0.198 | +1.07 | More support calls in the last 90 days go with higher churn risk, which suggests unresolved problems. |
| num__recency_days | 0.090 | not reported | Time since the last successful recharge is the second most useful signal. Direction not measured here. |
| num__tenure_months | 0.082 | -0.51 | Longer-standing subscribers are less likely to leave. |
| num__n_success_6m | 0.079 | not reported | Successful recharges in the last six months carry signal. Direction not measured here. |
| num__hd_hours_per_week | 0.067 | not reported | HD viewing is an engagement signal. Direction not measured here. |
| num__n_failed_6m | not in top five | +0.21 | More failed recharges go with higher churn risk, which points to payment friction. |

### Order in which the data was used
1. **Split first:** 20% of the rows (480 subscribers) were set aside as the test set before any modelling. They were not used for any other purpose.
2. **Training rows (1,440):** the imputers, scalers and encoders were fitted here, and the grid searches ran cross-validation within these rows only.
3. **Validation rows (480):** the model and alert threshold were chosen here, by cost.
4. **Test rows (480):** used once, after the model and threshold were fixed. The scores were written to `outputs/test_scores.csv`.

No imputer, scaler, encoder or threshold search saw test rows. The final model was not refitted on training and validation rows together, so the test scores come from the same model that was chosen on validation.

## Part C: Segments, Spend Model and Revenue at Risk

### K-means: choosing K
Features: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 subscribers, standardised with `StandardScaler`. KMeans used `n_init=10, random_state=42`.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

Inertia drops steeply up to K=4 and more gently afterwards, so the elbow is at about K=4. Silhouette is almost the same for K=3, 4 and 5 (0.340 to 0.346), so it does not separate them. I chose **K=4** because it sits at the elbow and gives four groups the retention desk can act on.

K=8 always has lower inertia than K=2 because more centroids sit closer to the points, so inertia falls with every extra cluster and cannot choose K by itself. K=2 has the best silhouette here because the data splits into two broad groups (short-tenure versus long-tenure), which is too coarse to be useful. Neither number alone picks K, so the elbow, the silhouette and business meaning must be read together.

### Segment profiles (K=4)
Churn was used only to describe the segments, never to build them. Cluster numbers are only labels and carry no order.

| Segment id | Name | Size | Mean tenure (months) | Mean hours/week | Mean recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 33% | Early-life onboarding calls and retention offers in the first months. |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 11% | Protect with loyalty rewards and priority support. |
| 1 | Engaged Mid-Value | 543 | 34.16 | 22.24 | 559.73 | 13% | Offer upgrades to higher plans and add-ons. |
| 0 | Light Viewers | 593 | 23.58 | 7.08 | 301.33 | 22% | Promote content and channels to raise engagement. |

### Assigning a new subscriber by hand
New subscriber: tenure 4 months, 15 hours per week, monthly recharge INR 520. After scaling with the fitted scaler: (-1.206, -0.323, -0.143). Euclidean distance to each centroid:

| Segment | Distance |
|---|---|
| 3 At-Risk | 0.153 |
| 0 Light Viewers | 1.708 |
| 1 Engaged Mid-Value | 2.094 |
| 2 Premium | 3.117 |

The nearest centroid is At-Risk (segment 3), and `kmeans.predict` gives the same segment. The assignments for all 2,400 subscribers are in `outputs/segments.csv`.

### Collinearity
Correlation between the four viewing features (subscribers, all 2,400 rows):

| | hours_watched | hd_hours | sports_hours | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927) and HD–channels (0.921). Sports–channels (0.891) is below the line.

### Spend model: predicting next-cycle recharge
Only subscribers with `churned = 0` were used (1,508 training and 378 test rows, `train_test_split(test_size=0.2, random_state=42)`). Each model is a pipeline of `StandardScaler` and the regressor. The regularised models were tuned with `GridSearchCV(cv=5, scoring="r2")` over alpha in {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}.

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---|---|---|---|---|
| Linear regression | - | - | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.994 | 0.993 | 20.11 | 24.65 |

All three models predict almost equally well on the test set, so accuracy does not separate them.

**Lasso's zero coefficients:** `tenure_months`, `hours_watched_per_week` and `channels_watched` are exactly zero. Lasso penalises the absolute size of each coefficient, so when several features carry the same information it keeps the one that explains the most and sets the others to zero. `hours_watched_per_week` is the most redundant of the viewing features, because HD, sports and channels together already carry its information, so it is the one that gets dropped. (`tenure_months` also drops out, which reflects its small effect once monthly recharge is in the model.)

### Stability of coefficients
Five 80% subsamples of the training rows (`sample(frac=0.8, random_state=k)`, k = 0 to 4) were each fitted with linear regression and with Ridge (alpha=30). Coefficient of `hours_watched_per_week` on standardised data:

| Fit | Linear regression | Ridge (alpha=30) |
|---|---|---|
| 1 | -5.73 | 13.26 |
| 2 | -1.71 | 15.55 |
| 3 | -4.84 | 13.58 |
| 4 | -7.74 | 13.02 |
| 5 | -4.73 | 13.79 |
| Population std (ddof=0) | 1.95 | 0.90 |

The linear coefficient changes sign between subsamples, and its size moves by several units, while the Ridge coefficient stays between 13 and 16. When features are correlated, the model can split credit between them in many ways, and a small change in the data changes which split it picks. Ridge's penalty holds the coefficients in check and makes them stable. So you can trust the model's predictions, but not the individual coefficients of correlated features.

### Revenue at risk
Predictions use the Ridge pipeline on the 480 test subscribers from Part B, including those who left. `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`. The 15 highest are in `outputs/retention_priority.csv`.

- Sum of revenue at risk across the 15: INR 8,689.90
- Churned among the 15: 12 of 15 (base rate 21%)


## Part D: Language-model tools

### Task 1: `llm_client.py`

`call_llm(messages, temperature=0.0, max_tokens=300)` sends a chat request with the `openai/gpt-4o-mini` model and returns the reply text. By default it calls `mock_llm.post`, so no API key or network is needed.

#### Modes
- **Default (mock):** requests go to the offline `mock_llm.post`. No internet or key is needed.
- **Live:** run with `LLM_MODE=live`. The same payload is sent with `requests.post` to the OpenRouter endpoint. The key is read from the `OPENROUTER_API_KEY` environment variable and is never stored in a file.

#### Behaviour
- Retries only on HTTP 429: at most 3 retries, waiting `BASE_DELAY * 2**n` (`BASE_DELAY = 0.05`).
- Raises `LLMError` at once for 400, 401 and 404, and for any other error status.
- A `finish_reason` of "length" is logged as a warning.

#### Demo results (`python llm_demo.py`)

| Demo | Result |
|---|---|
| (a) Authorization and URL | No Authorization header gives HTTP 401. A wrong URL gives HTTP 404. |
| (b) `max_tokens=3` | `finish_reason: length`, text `'I am'`, with a warning logged |
| (c) Memory | Alone: "I do not know your name." With history: "Your name is Asha." |
| (d) 30 calls with retry | 33 calls to post, 3 rate-limited responses recovered |

---

### Task 2: Ticket classifier

Run: `python ticket_classifier.py`

Readable tickets: 146

| Prompt | Valid | Correct | Accuracy |
|---|---|---|---|
| Weak | 0 of 146 | 0 | 0.00% |
| Zero-shot | 146 of 146 | 123 | 84.25% |
| Few-shot | 146 of 146 | 142 | 97.26% |

Rate limits recovered: 18 per prompt.

**Few-shot misses (each ticket mentions two intents):**
- T0041: plan_change, predicted billing. Recharge went through, and the subscriber wants to move to Premium.
- T0094: cancellation, predicted signal. Cancellation is requested because the picture keeps freezing.
- T0110: signal, predicted cancellation. "I do not want to cancel" is negated, but there is no signal.
- T0136: signal, predicted cancellation. Same pattern as T0110.

**How to fix them:** Add few-shot examples of tickets that mix a service problem with a cancellation or billing mention, and label each with the core issue. Add a rule to the prompt that a negated intent ("I do not want to cancel") should not decide the label.

**When chain-of-thought is worth its extra tokens:** It helps when a label depends on several steps of reasoning, such as weighing competing intents or applying a multi-part policy. It is not needed here, because each ticket maps to one of a few labels and few-shot prompting already reaches 97.26%.

---

---

### Task 3: Validated extraction with Pydantic

Run: `python ticket_extractor.py`
Writes: `outputs/ticket_extractions.jsonl`
Library versions: pydantic 2.14.4, langchain-core 1.8.4

| Check | result |
|---|---|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` | 4 |
| First-attempt failures | 32 (invalid JSON: 16, schema breaks: 16) |
| Rate limits recovered | 23 |
| Valid records with `wants_refund` true | 31 |
| Valid records with null `subscriber_id` | 75 |

**Production handling of `manual_review` tickets:** Send them to a human review queue with the ticket text and the validation errors attached, so an agent can fix the record by hand. Track how many arrive each day, because a rise in this count signals a prompt or model problem.

---

