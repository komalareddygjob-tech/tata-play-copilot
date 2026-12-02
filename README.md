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
