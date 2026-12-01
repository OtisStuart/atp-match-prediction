"""
01_prepare_data.py: clean the raw match data and write one tidy, chronologically
sorted file for the next stage. Standalone: no other project files needed.

Run it from a terminal:   python 01_prepare_data.py

Reads : atp_matches_2000_2026.csv  (in DATA_FOLDER)
Writes: matches_clean.parquet      (in DATA_FOLDER)


"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SETTINGS: change these to suit your machine
# ---------------------------------------------------------------------------
# The leading r means "raw string", so Windows backslashes are not treated as
# escape characters. Without the r, "\U" in "C:\Users" is a syntax error.
DATA_FOLDER = Path(r"C:\Users\otist\OneDrive\Documents\Machine Learning\ATP Prediction Model\data")
RAW_MATCHES_FILE = DATA_FOLDER / "raw.csv"
CLEAN_MATCHES_FILE = DATA_FOLDER / "processed.csv"
# Filtering choices (used in the steps below)
DROP_WALKOVERS = True       # no match was played, so drop
DROP_RETIREMENTS = False    # a result exists, so keep for now
EVAL_LEVELS = ["G", "M", "F", "A", "500", "250"]   # excludes Davis Cup (D) and Olympics (O)

# Split dates (used in step 7). Decide these once and don't move them after
# seeing results, or the test set stops being a fair check.
TRAIN_START = "2005-01-01"   # matches before this only warm up the ratings
TRAIN_END = "2021-12-31"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"

# Numeric order of rounds, used to sort matches within a tournament so that a
# player's R32 match is always processed before their R16 match (matters for Elo).
# TODO: check which round codes actually appear: df["round"].value_counts()
ROUND_ORDER = {
    "R128": 1, "R64": 2, "R32": 3, "R16": 4,
    "RR": 4,                 # round robin: played before the semis
    "QF": 5, "SF": 6,
    "BR": 6.5,               # Olympic bronze-medal match
    "3rd/4th": 6.5,          # Next Gen Finals third-place match   <-- add this
    "F": 7,
}


# Step 2: load with explicit types
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    """Read the raw CSV. low_memory=False stops pandas guessing types chunk by chunk."""
    if not RAW_MATCHES_FILE.exists():
        raise FileNotFoundError(
            f"Can't find {RAW_MATCHES_FILE}\n"
            "Check DATA_FOLDER and the filename at the top of this script."
        )
    df = pd.read_csv(RAW_MATCHES_FILE, low_memory=False)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    return df
 
 
def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Make every column the type it should be."""
    df = df.copy()
 
    # Dates: must go via string + explicit format. pd.to_datetime(20000103) with no
    # format reads it as nanoseconds since 1970 and silently gives a 1970 date.
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d")
 
    # IDs and codes are labels, not numbers: force to string.
    for col in ["tourney_id", "winner_id", "loser_id", "tourney_level"]:
        df[col] = df[col].astype(str)
 
    # Seeds: a stray "Q" sits in loser_seed, so the column loads as text.
    # errors="coerce" turns anything non-numeric into NaN. Count what it changed
    # so we know it only touched a handful of values.
    for col in ["winner_seed", "loser_seed"]:
        before = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        changed = df[col].isna().sum() - before
        print(f"  {col}: {changed} non-numeric value(s) turned into NaN")
 
    return df
 
 
# ---------------------------------------------------------------------------
# Step 3: integrity checks
# ---------------------------------------------------------------------------
def check_integrity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fail loudly on serious problems (assert stops the script). The only rows
    dropped are the few with no score or no round, since they can't be used.
    Returns the dataframe, because it may drop those rows.
    """
    # Serious problems: stop the script.
    for col in ["tourney_date", "winner_id", "loser_id", "tourney_id", "match_num"]:
        assert df[col].notna().all(), f"Missing values in {col}"
    assert df.duplicated(["tourney_id", "match_num"]).sum() == 0, "Duplicate matches found"
    assert (df["winner_id"] != df["loser_id"]).all(), "A player is playing themselves"
 
    # Known small gaps: a match with no score or no round can't be classified or
    # ordered. In this data it is 3 Davis Cup rows, so just drop and report.
    unusable = df["score"].isna() | df["round"].isna()
    if unusable.any():
        print(f"  dropping {unusable.sum()} row(s) with no score or round:")
        print(df.loc[unusable, ["tourney_name", "round", "score"]].to_string())
        df = df[~unusable].copy()
 
    # Any round code we haven't mapped would sort wrongly: stop and show it.
    unknown = set(df["round"]) - set(ROUND_ORDER)
    assert not unknown, f"Round codes missing from ROUND_ORDER: {unknown}"
 
    print("  integrity checks passed")
    return df
 
 
# ---------------------------------------------------------------------------
# Step 4: walkovers and retirements
# ---------------------------------------------------------------------------
def flag_walkovers_retirements(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_walkover / is_retirement columns, then drop rows per the settings."""
    df = df.copy()
    df["is_walkover"] = df["score"].str.contains("W/O", na=False)
    df["is_retirement"] = df["score"].str.contains("RET|DEF", na=False)
    print(f"  {df['is_walkover'].sum()} walkovers, {df['is_retirement'].sum()} retirements/defaults")
 
    if DROP_WALKOVERS:
        n = df["is_walkover"].sum()
        df = df[~df["is_walkover"]]
        print(f"  dropped {n} walkovers")
    if DROP_RETIREMENTS:
        n = df["is_retirement"].sum()
        df = df[~df["is_retirement"]]
        print(f"  dropped {n} retirements")
    return df.copy()
 
 
# ---------------------------------------------------------------------------
# Step 5: chronological sort (the one that matters most for Elo)
# ---------------------------------------------------------------------------
def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort by date, tournament, round order, then match_num, and add a unique match_id.
    Round order goes BEFORE match_num because match_num is not in round order for
    some tournaments in the source data.
    """
    df = df.copy()
    df["round_order"] = df["round"].map(ROUND_ORDER)
    # mergesort is stable, so ties keep their original relative order
    df = df.sort_values(
        ["tourney_date", "tourney_id", "round_order", "match_num"], kind="mergesort"
    ).reset_index(drop=True)
    df["match_id"] = df.index
    return df
 
 
# ---------------------------------------------------------------------------
# Step 6: light, safe cleaning (no imputing of serve stats or minutes)
# ---------------------------------------------------------------------------
def clean_light(df: pd.DataFrame) -> pd.DataFrame:
    """Safe fills and flags only. Serve stats and minutes are left alone on purpose."""
    df = df.copy()
 
    for side in ("winner", "loser"):
        # A blank entry means "direct acceptance" (the normal way in), not missing.
        df[f"{side}_entry"] = df[f"{side}_entry"].fillna("DA")
        # A missing rank means unranked. Flag it, don't invent a number.
        df[f"{side}_unranked"] = df[f"{side}_rank"].isna()
 
    # Height and hand are fixed player attributes, so we can borrow them from the
    # same player's other matches (using later rows does not leak anything).
    def stacked(col):
        """One long table of (player id, value) from both winner and loser columns."""
        w = df[["winner_id", f"winner_{col}"]].set_axis(["id", col], axis=1)
        l = df[["loser_id", f"loser_{col}"]].set_axis(["id", col], axis=1)
        return pd.concat([w, l]).dropna()
 
    ht_by_player = stacked("ht").groupby("id")["ht"].median()
    hand_by_player = stacked("hand").groupby("id")["hand"].agg(lambda s: s.mode().iat[0])
 
    for side in ("winner", "loser"):
        for col, lookup in (("ht", ht_by_player), ("hand", hand_by_player)):
            name = f"{side}_{col}"
            before = df[name].isna().sum()
            df[name] = df[name].fillna(df[f"{side}_id"].map(lookup))
            print(f"  {name}: filled {before - df[name].isna().sum()} of {before} missing")
 
    # Surface, indoor and draw size belong to the tournament, so fill from the
    # most common value among that tournament's other matches.
    for col in ("surface", "indoor", "draw_size"):
        mode_by_tourney = df.groupby("tourney_id")[col].agg(
            lambda s: s.mode().iat[0] if s.notna().any() else np.nan
        )
        before = df[col].isna().sum()
        df[col] = df[col].fillna(df["tourney_id"].map(mode_by_tourney))
        print(f"  {col}: filled {before - df[col].isna().sum()} of {before} missing")
 
    return df
 
 
# ---------------------------------------------------------------------------
# Step 7: flag, don't delete
# ---------------------------------------------------------------------------
def add_eligibility_and_split(df: pd.DataFrame) -> pd.DataFrame:
    """Keep every match (all of them update Elo) but label which ones to evaluate on."""
    df = df.copy()
 
    # Which matches count for training/evaluation (Davis Cup, Olympics are excluded).
    df["eval_eligible"] = df["tourney_level"].isin(EVAL_LEVELS) & ~df["is_walkover"]
 
    # Which period each match falls in. np.select takes the first condition that is
    # true, so the order matters: burn_in, then train, then val, else test.
    ts = pd.Timestamp
    assert ts(TRAIN_START) < ts(TRAIN_END) < ts(VAL_END) < ts(TEST_START), "Split dates out of order"
    d = df["tourney_date"]
    df["split"] = np.select(
        [d < ts(TRAIN_START), d <= ts(TRAIN_END), d <= ts(VAL_END)],
        ["burn_in", "train", "val"],
        default="test",
    )
    return df
 
 
# ---------------------------------------------------------------------------
# Step 8: save and report
# ---------------------------------------------------------------------------
def save_and_report(df: pd.DataFrame) -> None:
    """Write parquet (keeps dtypes; needs pyarrow) and print a sanity summary."""
    df.to_parquet(CLEAN_MATCHES_FILE, index=False)
    print(f"\nSaved {len(df):,} rows to {CLEAN_MATCHES_FILE}")
 
    print(f"\nDate range: {df['tourney_date'].min().date()} -> {df['tourney_date'].max().date()}")
 
    print("\nRows per split (eval_eligible rows in brackets):")
    for name in ["burn_in", "train", "val", "test"]:
        part = df[df["split"] == name]
        print(f"  {name:8s} {len(part):6,d}  ({part['eval_eligible'].sum():,})")
 
    missing = df.isna().mean().loc[lambda s: s > 0].sort_values(ascending=False)
    print("\nRemaining missing values (share of rows):")
    print(missing.round(3).to_string())
 
 
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_raw()
    print("Step 2: fix_types")
    df = fix_types(df)
    print("Step 3: check_integrity")
    df = check_integrity(df)
    print("Step 4: flag_walkovers_retirements")
    df = flag_walkovers_retirements(df)
    print("Step 5: sort_chronologically")
    df = sort_chronologically(df)
    print("Step 6: clean_light")
    df = clean_light(df)
    print("Step 7: add_eligibility_and_split")
    df = add_eligibility_and_split(df)
    save_and_report(df)
 
 
if __name__ == "__main__":
    main()