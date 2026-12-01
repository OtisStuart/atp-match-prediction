"""
02_build_features.py: turn the clean match table into a leak-free feature table
for the model. Standalone: no other project files needed.

Run it from a terminal:   python 02_build_features.py

Reads : matches_clean.csv   (written by 01_prepare_data.py, in DATA_FOLDER)
Writes: features.csv        (in DATA_FOLDER)

THE ONE RULE: a feature for a match may only use information that existed BEFORE
that match was played. Every step below is built around it, and check_no_leakage
proves it at the end.

Works with .csv or .parquet: just change the two filenames below.

Needs:  pip install pandas numpy   (plus pyarrow only if you use parquet)
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SETTINGS: change these to suit your machine (use the same DATA_FOLDER as 01)
# ---------------------------------------------------------------------------
DATA_FOLDER = Path(r"C:\Users\otist\OneDrive\Documents\Machine Learning\ATP Prediction Model\data")

CLEAN_MATCHES_FILE = DATA_FOLDER / "processed.csv"
FEATURES_FILE = DATA_FOLDER / "features.csv"

RANDOM_SEED = 42            # fixes the random A/B assignment so reruns match

# Elo: K = ELO_K_BASE / (matches_played + ELO_K_OFFSET) ** ELO_K_SHAPE
ELO_START = 1500
ELO_K_BASE = 250
ELO_K_OFFSET = 5
ELO_K_SHAPE = 0.4
SURFACE_ELO_WEIGHT = 0.5    # blended Elo = w * surface Elo + (1 - w) * overall Elo

FORM_WINDOWS = [10, 20]     # rolling windows, in matches, for win-rate features
STAT_WINDOW = 20            # rolling window for serve/return stats
MIN_PRIOR_MATCHES = 10      # a player needs this many earlier matches to be "reliable"

# Per-player form columns that compute_form creates (names without winner_/loser_).
FORM_COLS = (
    [f"win_rate_{n}" for n in FORM_WINDOWS]
    + ["serve_won", "return_won", "first_in", "days_since_last", "matches_last_30d"]
)

# Player attributes that get copied into A_ / B_ slots in randomise_ab.
PLAYER_ATTRS = (
    ["id", "name", "rank", "rank_points", "age", "ht", "hand",
     "elo_pre", "surf_elo_pre", "blend_elo_pre", "n_prior", "h2h_wins_pre"]
    + FORM_COLS
)

# The columns the model is allowed to see (everything is A minus B, or match context).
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
# File helpers: work for .csv and .parquet
# ---------------------------------------------------------------------------
def read_table(path: Path) -> pd.DataFrame:
    with open(path, "rb") as f:
        magic = f.read(4)

    # Parquet files start with b"PAR1"
    if magic == b"PAR1" or path.suffix == ".parquet":
        return pd.read_parquet(path)

    # Excel (.xlsx) files are zip archives starting with b"PK\x03\x04"
    if magic == b"PK\x03\x04" or path.suffix == ".xlsx":
        return pd.read_excel(path, parse_dates=["tourney_date"])

    # Standard CSV fallback
    return pd.read_csv(
        path,
        low_memory=False,
        encoding="latin-1",
        parse_dates=["tourney_date"],
        dtype={"tourney_id": str, "winner_id": str, "loser_id": str, "tourney_level": str},
    )


def write_table(df: pd.DataFrame, path: Path) -> None:
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Step 1: load
# ---------------------------------------------------------------------------
def load_clean() -> pd.DataFrame:
    """Read the cleaned matches and confirm they are in strict chronological order."""
    if not CLEAN_MATCHES_FILE.exists():
        raise FileNotFoundError(f"Can't find {CLEAN_MATCHES_FILE}\nRun 01_prepare_data.py first.")
    df = read_table(CLEAN_MATCHES_FILE)
    assert (df["match_id"].values == np.arange(len(df))).all(), "match_id is not 0..n-1"
    assert df["tourney_date"].is_monotonic_increasing, "matches are not in date order"
    print(f"Loaded {len(df):,} matches")
    return df


# ---------------------------------------------------------------------------
# Step 2: Elo ratings
# ---------------------------------------------------------------------------
def k_factor(n_played: int) -> float:
    """New players' ratings move a lot, established players' ratings move little."""
    return ELO_K_BASE / (n_played + ELO_K_OFFSET) ** ELO_K_SHAPE


def expected(r_a: float, r_b: float) -> float:
    """Probability that a player rated r_a beats one rated r_b."""
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))


def compute_elo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Walk through the matches in order. For each match: RECORD both players' ratings
    first, THEN update them. Recording before updating is what keeps it leak-free.
    """
    df = df.copy()

    # Running state: always holds the CURRENT value for each player.
    elo = defaultdict(lambda: ELO_START)          # key = player id
    surf_elo = defaultdict(lambda: ELO_START)     # key = (player id, surface)
    n_played = defaultdict(int)                   # key = player id
    surf_n = defaultdict(int)                     # key = (player id, surface)

    # Results: one value per match, captured BEFORE that match's update.
    w_elo_pre, l_elo_pre = [], []
    w_surf_pre, l_surf_pre = [], []
    w_n_pre, l_n_pre = [], []

    for w, l, s in zip(df["winner_id"], df["loser_id"], df["surface"]):
        has_surface = pd.notna(s)

        # 1) RECORD
        w_elo_pre.append(elo[w])
        l_elo_pre.append(elo[l])
        w_surf_pre.append(surf_elo[w, s] if has_surface else elo[w])
        l_surf_pre.append(surf_elo[l, s] if has_surface else elo[l])
        w_n_pre.append(n_played[w])
        l_n_pre.append(n_played[l])

        # 2) UPDATE overall rating (each player uses their own K)
        p = expected(elo[w], elo[l])
        k_w, k_l = k_factor(n_played[w]), k_factor(n_played[l])
        elo[w] += k_w * (1 - p)
        elo[l] -= k_l * (1 - p)
        n_played[w] += 1
        n_played[l] += 1

        # 3) UPDATE surface rating (skipped when the surface is unknown)
        if has_surface:
            ps = expected(surf_elo[w, s], surf_elo[l, s])
            ks_w, ks_l = k_factor(surf_n[w, s]), k_factor(surf_n[l, s])
            surf_elo[w, s] += ks_w * (1 - ps)
            surf_elo[l, s] -= ks_l * (1 - ps)
            surf_n[w, s] += 1
            surf_n[l, s] += 1

    assert len(w_elo_pre) == len(df)
    df["winner_elo_pre"], df["loser_elo_pre"] = w_elo_pre, l_elo_pre
    df["winner_surf_elo_pre"], df["loser_surf_elo_pre"] = w_surf_pre, l_surf_pre
    df["winner_n_prior"], df["loser_n_prior"] = w_n_pre, l_n_pre
    for side in ("winner", "loser"):
        df[f"{side}_blend_elo_pre"] = (
            SURFACE_ELO_WEIGHT * df[f"{side}_surf_elo_pre"]
            + (1 - SURFACE_ELO_WEIGHT) * df[f"{side}_elo_pre"]
        )
    return df


# ---------------------------------------------------------------------------
# Step 3: recent form and workload (from PRIOR matches only)
# ---------------------------------------------------------------------------
def prior_rolling(long: pd.DataFrame, col: str, window: int, min_periods: int, how: str) -> pd.Series:
    """
    Rolling mean/sum of `col` over each player's previous `window` matches.
    shift(1) first, so the current match is never part of its own average.
    """
    shifted = long.groupby("player_id")[col].shift(1)
    rolled = shifted.groupby(long["player_id"]).rolling(window, min_periods=min_periods)
    out = rolled.mean() if how == "mean" else rolled.sum()
    return out.reset_index(level=0, drop=True)   # back to the original row index


def compute_form(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling form, serve/return strength, rest and workload per player."""
    df = df.copy()

    # 1) A LONG table: two rows per match, one from each player's point of view.
    def one_side(is_winner: bool) -> pd.DataFrame:
        me, mine, theirs = ("winner", "w", "l") if is_winner else ("loser", "l", "w")
        return pd.DataFrame({
            "match_id": df["match_id"],
            "tourney_date": df["tourney_date"],
            "player_id": df[f"{me}_id"],
            "is_winner": is_winner,
            "won": 1.0 if is_winner else 0.0,
            # serve points won  = (1st won + 2nd won) / serve points
            "serve_num": df[f"{mine}_1stWon"] + df[f"{mine}_2ndWon"],
            "serve_den": df[f"{mine}_svpt"],
            # return points won = opponent's serve points that the opponent LOST
            "ret_num": df[f"{theirs}_svpt"] - df[f"{theirs}_1stWon"] - df[f"{theirs}_2ndWon"],
            "ret_den": df[f"{theirs}_svpt"],
            # first serve in
            "first_num": df[f"{mine}_1stIn"],
            "first_den": df[f"{mine}_svpt"],
        })

    long = pd.concat([one_side(True), one_side(False)], ignore_index=True)
    long = long.sort_values(["player_id", "match_id"]).reset_index(drop=True)

    # 2) Win rate over the last N matches
    for n in FORM_WINDOWS:
        long[f"win_rate_{n}"] = prior_rolling(long, "won", n, min_periods=3, how="mean")

    # 3) Serve / return strength: ratio of rolling SUMS (weights big matches properly).
    #    Matches with no recorded stats are simply skipped, never filled in.
    for name, num, den in (("serve_won", "serve_num", "serve_den"),
                           ("return_won", "ret_num", "ret_den"),
                           ("first_in", "first_num", "first_den")):
        top = prior_rolling(long, num, STAT_WINDOW, min_periods=5, how="sum")
        bottom = prior_rolling(long, den, STAT_WINDOW, min_periods=5, how="sum")
        long[name] = top / bottom

    # 4) Rest: days since this player's previous match (capped at 60)
    gap = long["tourney_date"] - long.groupby("player_id")["tourney_date"].shift(1)
    long["days_since_last"] = gap.dt.days.clip(upper=60)

    # 5) Workload: matches in the 30 days before this one. Because rows are in
    #    order, "position within the player's history" minus "first match inside
    #    the 30-day window" counts only earlier matches.
    dates = long["tourney_date"].to_numpy(dtype="datetime64[ns]")
    load = np.zeros(len(long))
    for pos in long.groupby("player_id").indices.values():
        d = dates[pos]
        first_in_window = np.searchsorted(d, d - np.timedelta64(30, "D"), side="left")
        load[pos] = np.arange(len(pos)) - first_in_window
    long["matches_last_30d"] = load

    # 6) Merge back onto the match table, once for the winner and once for the loser
    for is_winner, prefix in ((True, "winner"), (False, "loser")):
        part = (long.loc[long["is_winner"] == is_winner]
                    .set_index("match_id")[FORM_COLS]
                    .add_prefix(f"{prefix}_"))
        df = df.join(part, on="match_id")
    return df


# ---------------------------------------------------------------------------
# Step 4: head-to-head
# ---------------------------------------------------------------------------
def compute_h2h(df: pd.DataFrame) -> pd.DataFrame:
    """How many times each player had beaten the other BEFORE this match."""
    df = df.copy()
    wins = defaultdict(int)          # key = (winner, loser): times winner beat loser
    w_pre, l_pre = [], []
    for w, l in zip(df["winner_id"], df["loser_id"]):
        w_pre.append(wins[w, l])     # record first ...
        l_pre.append(wins[l, w])
        wins[w, l] += 1              # ... then update
    df["winner_h2h_wins_pre"] = w_pre
    df["loser_h2h_wins_pre"] = l_pre
    return df


# ---------------------------------------------------------------------------
# Step 5: randomise players into A and B (removes the label leak)
# ---------------------------------------------------------------------------
def randomise_ab(df: pd.DataFrame) -> pd.DataFrame:
    """
    The data lists the WINNER first, so the answer would be built into the column
    order. Randomly assign each match's two players to slots A and B instead.
    """
    df = df.copy()
    rng = np.random.default_rng(RANDOM_SEED)
    flip = rng.random(len(df)) < 0.5            # True -> A is the LOSER

    for col in PLAYER_ATTRS:
        w, l = df[f"winner_{col}"], df[f"loser_{col}"]
        df[f"A_{col}"] = w.where(~flip, l)
        df[f"B_{col}"] = l.where(~flip, w)

    df["A_wins"] = (~flip).astype(int)
    return df


# ---------------------------------------------------------------------------
# Step 6: differences and match context
# ---------------------------------------------------------------------------
def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """A minus B differences plus match context: the columns the model actually sees."""
    df = df.copy()

    # Ratings
    df["elo_diff"] = df["A_elo_pre"] - df["B_elo_pre"]
    df["surf_elo_diff"] = df["A_surf_elo_pre"] - df["B_surf_elo_pre"]
    df["blend_elo_diff"] = df["A_blend_elo_pre"] - df["B_blend_elo_pre"]
    df["elo_prob"] = 1 / (1 + 10 ** (-df["blend_elo_diff"] / 400))   # Elo's own P(A wins)

    # Rankings: log scale, positive means A is the better-ranked player.
    # Unranked players are NaN, because "no rank" is not a number.
    df["log_rank_diff"] = np.log(df["B_rank"]) - np.log(df["A_rank"])
    df["log_points_diff"] = np.log(df["A_rank_points"]) - np.log(df["B_rank_points"])

    # Physical
    df["age_diff"] = df["A_age"] - df["B_age"]
    df["height_diff"] = df["A_ht"] - df["B_ht"]
    df["A_lefty"] = (df["A_hand"] == "L").astype(int)
    df["B_lefty"] = (df["B_hand"] == "L").astype(int)

    # Head to head
    df["h2h_diff"] = df["A_h2h_wins_pre"] - df["B_h2h_wins_pre"]
    df["h2h_total"] = df["A_h2h_wins_pre"] + df["B_h2h_wins_pre"]

    # Form
    for c in FORM_COLS:
        df[f"{c}_diff"] = df[f"A_{c}"] - df[f"B_{c}"]

    # Context (not differences)
    df["is_indoor"] = df["indoor"].map({"I": 1.0, "O": 0.0})      # NaN stays NaN
    for surface in ("Hard", "Clay", "Grass", "Carpet"):
        df[f"surf_{surface.lower()}"] = (df["surface"] == surface).astype(int)
    for level in ("G", "M", "500"):
        df[f"lvl_{level}"] = (df["tourney_level"] == level).astype(int)

    df["enough_history"] = (
        (df["A_n_prior"] >= MIN_PRIOR_MATCHES) & (df["B_n_prior"] >= MIN_PRIOR_MATCHES)
    )
    return df


# ---------------------------------------------------------------------------
# Step 7: leakage checks
# ---------------------------------------------------------------------------
def check_no_leakage(clean: pd.DataFrame, df: pd.DataFrame) -> None:
    """Prove the features only use the past. Raises AssertionError if they don't."""
    # 1) Nobody has a rating or history before their first match
    for side in ("winner", "loser"):
        first = df[f"{side}_n_prior"] == 0
        assert (df.loc[first, f"{side}_elo_pre"] == ELO_START).all(), "first-match Elo is not the start rating"
    print("  ok: first matches start at the initial rating")

    # 2) The target is a coin flip, so column order carries no information
    mean = df["A_wins"].mean()
    assert 0.48 < mean < 0.52, f"A_wins mean is {mean:.3f}, A/B assignment is not random"
    print(f"  ok: A_wins mean {mean:.3f}")

    # 3) No raw match statistic can slip in as a feature
    banned = [c for c in MODEL_FEATURES if c.startswith(("w_", "l_")) or c in ("score", "minutes")]
    assert not banned, f"post-match columns used as features: {banned}"
    print("  ok: no post-match columns among the model features")

    # 4) TRUNCATION TEST: rebuild the features using only the first K matches. If any
    #    feature for those matches changes, the full run was using the future.
    k = len(clean) // 3
    part = compute_h2h(compute_form(compute_elo(clean.iloc[:k].copy())))
    new_cols = [c for c in part.columns if c not in clean.columns]
    for c in new_cols:
        full_vals = df[c].iloc[:k].to_numpy(dtype=float)
        part_vals = part[c].to_numpy(dtype=float)
        assert np.allclose(full_vals, part_vals, equal_nan=True), f"{c} changes when the future is removed"
    print(f"  ok: truncation test passed on {len(new_cols)} feature columns ({k:,} matches)")

    # 5) BRUTE FORCE: recompute some features the slow, obvious way for random matches
    rng = np.random.default_rng(0)
    win_ids, lose_ids = clean["winner_id"].to_numpy(), clean["loser_id"].to_numpy()
    for i in rng.choice(len(clean), 200, replace=False):
        pid, opp = win_ids[i], lose_ids[i]
        played = (win_ids[:i] == pid) | (lose_ids[:i] == pid)
        won = (win_ids[:i] == pid)[played]
        assert df.at[i, "winner_n_prior"] == played.sum(), f"n_prior wrong at match {i}"
        if played.sum() >= 3:
            assert abs(df.at[i, "winner_win_rate_10"] - won[-10:].mean()) < 1e-9, f"win rate wrong at {i}"
        h2h = ((win_ids[:i] == pid) & (lose_ids[:i] == opp)).sum()
        assert df.at[i, "winner_h2h_wins_pre"] == h2h, f"h2h wrong at match {i}"
    print("  ok: 200 random matches recomputed by brute force")


# ---------------------------------------------------------------------------
# Step 8: save and report
# ---------------------------------------------------------------------------
def save_and_report(df: pd.DataFrame) -> None:
    """Keep only what the model needs (no raw match stats) and print sanity checks."""
    keep = [
        "match_id", "tourney_date", "tourney_id", "tourney_name", "round", "surface",
        "tourney_level", "split", "eval_eligible", "enough_history",
        "A_id", "B_id", "A_name", "B_name", "A_rank", "B_rank", "A_wins",
    ] + MODEL_FEATURES
    out = df[keep]
    write_table(out, FEATURES_FILE)
    print(f"\nSaved {len(out):,} rows, {out.shape[1]} columns to {FEATURES_FILE}")

    print(f"\nA_wins mean (should be close to 0.5): {out['A_wins'].mean():.3f}")
    print("\nRows per split:")
    print(out["split"].value_counts().to_string())

    # Sanity: on matches we would actually evaluate on, does Elo beat rank?
    ok = out[(out["split"] != "burn_in") & out["eval_eligible"] & out["enough_history"]]
    elo_acc = ((ok["blend_elo_diff"] > 0).astype(int) == ok["A_wins"]).mean()
    ranked = ok.dropna(subset=["A_rank", "B_rank"])
    rank_acc = ((ranked["A_rank"] < ranked["B_rank"]).astype(int) == ranked["A_wins"]).mean()
    print(f"\nOn {len(ok):,} evaluable matches:")
    print(f"  higher blended Elo wins : {elo_acc:.3f}   (expect about 0.66-0.67)")
    print(f"  better-ranked player    : {rank_acc:.3f}   (expect about 0.65)")

    print("\nMissing values in the model features (share of rows):")
    print(out[MODEL_FEATURES].isna().mean().loc[lambda s: s > 0].round(3).sort_values(ascending=False).to_string())


# ---------------------------------------------------------------------------
def main() -> None:
    clean = load_clean()
    print("Step 2: compute_elo")
    df = compute_elo(clean)
    print("Step 3: compute_form")
    df = compute_form(df)
    print("Step 4: compute_h2h")
    df = compute_h2h(df)
    print("Step 5: randomise_ab")
    df = randomise_ab(df)
    print("Step 6: build_model_features")
    df = build_model_features(df)
    print("Step 7: check_no_leakage")
    check_no_leakage(clean, df)
    save_and_report(df)


if __name__ == "__main__":
    main()