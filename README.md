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
