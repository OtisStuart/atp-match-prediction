# ATP Tennis Match Outcome Prediction

A leak-free, chronological machine learning pipeline predicting ATP tour match outcomes across 80,000+ historical matches using dynamic Elo ratings, rolling serve/return efficiency, and regularized gradient boosting.

## Key Engineering & Modeling Principles
- **Strict Temporal Hygiene:** All ratings, head-to-head records, and rolling windows (`shift(1)`) are computed strictly from pre-match data. Verified free of look-ahead bias via automated dataset truncation tests and brute-force historical spot checks.
- **Dynamic & Surface-Weighted Elo:** Custom overall and surface-specific Elo ratings with a decaying learning rate $K = \frac{250}{(n + 5)^{0.4}}$ to adapt rapidly to emerging players while stabilizing veteran ratings.
- **Point-Weighted Rolling Form:** Serve points won, return points won, and first-serve percentages computed via ratios of rolling sums (weighting 5-set matches appropriately), alongside rest and 30-day workload indicators.

## Validation Results (4,828 Out-of-Sample Matches)

| Model | Accuracy | Log Loss | Brier Score |
| :--- | :---: | :---: | :---: |
| 1. Rank Baseline (`log_rank_diff`) | 63.26% | 0.6381 | 0.2236 |
| 2a. Raw Elo Formula (`elo_prob`) | 64.27% | 0.6316 | 0.2203 |
| 2b. Logistic Regression (Elo + Rank) | 64.73% | 0.6220 | 0.2168 |
| 3. HistGradientBoosting (Regularized) | **65.16%** | **0.6153** | **0.2140** |

## Probability Calibration
![Validation Calibration Curve](results/calibration_plot.png)

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place raw ATP match CSVs (from [Jeff Sackmann's `tennis_atp`](https://github.com/JeffSackmann/tennis_atp)) into `data/`
3. Run the pipeline sequentially:
   ```bash
   python src/01_prepare_data.py
   python src/02_build_features.py
   python src/03_train_evaluate.py