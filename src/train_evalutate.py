"""
train_evaluate.py (03_train_evaluate.py):
1. Evaluates the "higher rank wins" baseline on the validation split.
2. Fits Logistic Regression on Elo and Rank differences and verifies it beats the rank baseline.
3. Trains a HistGradientBoostingClassifier on all model features + post-hoc calibration.
4. Reports Accuracy, Log Loss, and Brier Score, and saves a calibration plot.

Run from terminal:  python train_evaluate.py
Needs:              pip install pandas numpy scikit-learn matplotlib
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
DATA_FOLDER = Path(r"C:\Users\otist\OneDrive\Documents\Machine Learning\ATP Prediction Model\data")
RESULTS_FOLDER = Path(r"C:\Users\otist\OneDrive\Documents\Machine Learning\ATP Prediction Model\results")
FEATURES_FILE = DATA_FOLDER / "features.csv"
PLOT_FILE = RESULTS_FOLDER / "calibration_plot.png"

RANDOM_SEED = 42

# Must match the feature columns exported by build_features.py
FORM_COLS = [
    "win_rate_10", "win_rate_20",
    "serve_won", "return_won", "first_in",
    "days_since_last", "matches_last_30d",
]

MODEL_FEATURES = (
    ["elo_diff", "surf_elo_diff", "blend_elo_diff", "elo_prob",
     "log_rank_diff", "log_points_diff", "age_diff", "height_diff",
     "A_lefty", "B_lefty", "h2h_diff", "h2h_total"]
    + [f"{c}_diff" for c in FORM_COLS]
    + ["best_of", "round_order", "is_indoor",
       "surf_hard", "surf_clay", "surf_grass", "surf_carpet",
       "lvl_G", "lvl_M", "lvl_500"]
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Can't find {path}. Run build_features.py first.")

    with open(path, "rb") as f:
        magic = f.read(4)

    if magic == b"PAR1" or path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(
            path,
            low_memory=False,
            parse_dates=["tourney_date"],
            dtype={"tourney_id": str, "A_id": str, "B_id": str, "tourney_level": str},
        )
    return df


def evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute Accuracy, Log Loss, and Brier Score, clipping probabilities safely."""
    y_prob_clipped = np.clip(y_prob, 1e-6, 1 - 1e-6)
    acc = accuracy_score(y_true, y_prob_clipped >= 0.5)
    ll = log_loss(y_true, y_prob_clipped)
    brier = brier_score_loss(y_true, y_prob_clipped)
    print(f"  {name:<34} | Acc: {acc:.4f} | LogLoss: {ll:.4f} | Brier: {brier:.4f}")
    return {"name": name, "y_prob": y_prob_clipped, "acc": acc, "log_loss": ll, "brier": brier}


def plot_calibration(y_true: np.ndarray, results: list[dict], save_path: Path) -> None:
    """Plot reliability curves for all evaluated models on the validation set."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    ax1.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")

    for res in results:
        prob_true, prob_pred = calibration_curve(y_true, res["y_prob"], n_bins=10, strategy="uniform")
        label = f"{res['name']} (Brier={res['brier']:.4f}, LL={res['log_loss']:.4f})"
        ax1.plot(prob_pred, prob_true, marker="o", linewidth=1.8, label=label)
        ax2.hist(res["y_prob"], range=(0, 1), bins=20, histtype="step", linewidth=1.5, label=res["name"])

    ax1.set_ylabel("Actual A Win Rate")
    ax1.set_title("Validation Set Calibration Curves")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Predicted Probability P(A wins)")
    ax2.set_ylabel("Match Count")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nSaved calibration plot to: {save_path}")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_features(FEATURES_FILE)
    print(f"Loaded {len(df):,} total rows from {FEATURES_FILE.name}")
    print("Available splits:\n", df["split"].value_counts().to_string(), "\n")

    # Filter to evaluable matches (matches with valid target and sufficient prior history)
    evaluable = df[df["eval_eligible"] & df["enough_history"]].copy()

    train_df = evaluable[evaluable["split"] == "train"].copy()
    val_df = evaluable[evaluable["split"].isin(["val", "valid", "validation"])].copy()

    # Fallback if your split column uses year-based labels or only train/test
    if len(val_df) == 0:
        raise ValueError(
            f"No validation rows found! Found split labels: {df['split'].unique().tolist()}. "
            "Update the val_df filter in train_evaluate.py to match your validation split name."
        )

    y_train = train_df["A_wins"].to_numpy()
    y_val = val_df["A_wins"].to_numpy()

    print(f"Train matches (evaluable): {len(train_df):,}")
    print(f"Val matches   (evaluable): {len(val_df):,}\n")
    print("=" * 80)
    print("STEP 1 & 2: BASELINES (Validation Set)")
    print("=" * 80)

    results = []

    # -----------------------------------------------------------------------
    # 1. Baseline A: "Higher Rank Wins" (calibrated via 1-feature Logistic Regression
    #    on log_rank_diff so it produces valid probabilities for Log Loss / Brier)
    # -----------------------------------------------------------------------
    rank_cols = ["log_rank_diff"]
    rank_pipe = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0.0),
        LogisticRegression(random_state=RANDOM_SEED),
    )
    rank_pipe.fit(train_df[rank_cols], y_train)
    val_prob_rank = rank_pipe.predict_proba(val_df[rank_cols])[:, 1]
    res_rank = evaluate_predictions("1. Rank Baseline (log_rank_diff)", y_val, val_prob_rank)
    results.append(res_rank)

    # Raw uncalibrated Elo probability directly from formula (for reference)
    val_prob_raw_elo = val_df["elo_prob"].fillna(0.5).to_numpy()
    res_raw_elo = evaluate_predictions("2a. Raw Elo Formula (elo_prob)", y_val, val_prob_raw_elo)
    results.append(res_raw_elo)

    # -----------------------------------------------------------------------
    # 2. Baseline B: Logistic Regression on Elo + Rank differences
    # -----------------------------------------------------------------------
    elo_rank_cols = ["elo_diff", "surf_elo_diff", "blend_elo_diff", "log_rank_diff", "log_points_diff"]
    elo_rank_pipe = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0.0),
        StandardScaler(),
        LogisticRegression(C=1.0, random_state=RANDOM_SEED),
    )
    elo_rank_pipe.fit(train_df[elo_rank_cols], y_train)
    val_prob_elo_rank = elo_rank_pipe.predict_proba(val_df[elo_rank_cols])[:, 1]
    res_elo_rank = evaluate_predictions("2b. LogReg (Elo + Rank diffs)", y_val, val_prob_elo_rank)
    results.append(res_elo_rank)

    # -----------------------------------------------------------------------
    # Sanity Gate: Elo + Rank MUST beat Rank-only baseline
    # -----------------------------------------------------------------------
    if res_elo_rank["log_loss"] >= res_rank["log_loss"]:
        raise RuntimeError(
            f"\n[SANITY CHECK FAILED] Elo + Rank LogLoss ({res_elo_rank['log_loss']:.4f}) "
            f"did NOT beat Rank-only LogLoss ({res_rank['log_loss']:.4f}).\n"
            "Check upstream data for Elo calculation bugs or date sorting issues before proceeding."
        )
    print("\n  [OK] Sanity check passed: Elo + Rank beats Rank baseline on validation Log Loss.")

    # -----------------------------------------------------------------------
    # 3. Gradient Boosting (Full Feature Set) + Post-Hoc Calibration
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 3: GRADIENT BOOSTING & CALIBRATION (Validation Set)")
    print("=" * 80)

    # HistGradientBoosting natively handles NaNs (no imputation needed for missing stats/ranks)
    gb_base = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_SEED,
    )
    gb_base.fit(train_df[MODEL_FEATURES], y_train)
    val_prob_gb = gb_base.predict_proba(val_df[MODEL_FEATURES])[:, 1]
    res_gb = evaluate_predictions("3a. HistGradientBoosting (Raw)", y_val, val_prob_gb)
    results.append(res_gb)

    # Calibrated Gradient Boosting (Platt / sigmoid scaling via 5-fold CV on train set)
    gb_calibrated = CalibratedClassifierCV(
        estimator=HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=RANDOM_SEED,
        ),
        method="sigmoid",
        cv=5,
    )
    gb_calibrated.fit(train_df[MODEL_FEATURES], y_train)
    val_prob_gb_cal = gb_calibrated.predict_proba(val_df[MODEL_FEATURES])[:, 1]
    res_gb_cal = evaluate_predictions("3b. HistGradientBoosting (Calibrated)", y_val, val_prob_gb_cal)
    results.append(res_gb_cal)

    # Plot all calibration curves together
    plot_calibration(y_val, results, PLOT_FILE)


if __name__ == "__main__":
    main()