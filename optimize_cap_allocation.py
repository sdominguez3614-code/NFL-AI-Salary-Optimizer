import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CAP_PATH = "data/fabricated/team_season_cap_data.csv"
Y_PATH = "data/fabricated/team_season_outcomes_fabricated.csv"

FEATURE_COLS = [
    "qb_pct", "rb_pct", "wrte_pct", "ol_pct", "dledge_pct",
    "lb_pct", "cb_pct", "s_pct", "st_pct", "misc_pct"
]

RANGES = {
    "qb_pct":     (0.10, 0.22),
    "rb_pct":     (0.03, 0.12),
    "wrte_pct":   (0.10, 0.28),
    "ol_pct":     (0.12, 0.30),
    "dledge_pct": (0.10, 0.25),
    "lb_pct":     (0.03, 0.12),
    "cb_pct":     (0.03, 0.15),
    "s_pct":      (0.02, 0.10),
    "st_pct":     (0.01, 0.06),
    "misc_pct":   (0.00, 0.00)
}

PRETTY_NAMES = {
    "qb_pct": "QB",
    "rb_pct": "RB",
    "wrte_pct": "WR/TE",
    "ol_pct": "OL",
    "dledge_pct": "DL/EDGE",
    "lb_pct": "LB",
    "cb_pct": "CB",
    "s_pct": "S",
    "st_pct": "ST",
    "misc_pct": "MISC"
}

OUT_BEST = Path("data/fabricated/optimizer_best_allocation.csv")


def train_model(random_state=7):

    Xdf = pd.read_csv(CAP_PATH)
    ydf = pd.read_csv(Y_PATH)

    df = Xdf.merge(ydf, on=["team", "season"], how="inner")

    if df.empty:
        raise ValueError("Merge produced 0 rows")

    X = df[FEATURE_COLS]
    y = df["wins"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state
    )

    model = RandomForestRegressor(
    n_estimators=800,
    random_state=random_state,
    n_jobs=-1,
    min_samples_leaf=5
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("=== Model sanity check ===")
    print("Rows:", len(df))
    print("MAE:", round(mean_absolute_error(y_test, preds), 3))
    print("R2:", round(r2_score(y_test, preds), 3))
    print()

    return model


def sample_feasible_allocations(n, rng):

    mins = np.array([RANGES[c][0] for c in FEATURE_COLS])
    maxs = np.array([RANGES[c][1] for c in FEATURE_COLS])

    fixed = mins == maxs
    free = ~fixed

    fixed_sum = mins[fixed].sum()

    if fixed_sum > 1:
        raise ValueError("Fixed allocations exceed 1")

    target = 1 - fixed_sum

    free_mins = mins[free]
    free_maxs = maxs[free]

    if free_mins.sum() > target:
        raise ValueError("Minimum ranges exceed remaining cap")

    if free_maxs.sum() < target:
        raise ValueError("Maximum ranges too small")

    allocs = np.zeros((n, len(FEATURE_COLS)))

    allocs[:, fixed] = mins[fixed]

    slack_caps = free_maxs - free_mins
    slack_total = target - free_mins.sum()

    for i in range(n):

        weights = rng.dirichlet(np.ones(len(free_mins)))

        extra = weights * slack_total

        extra = np.minimum(extra, slack_caps)

        row = free_mins + extra

        allocs[i, free] = row

    row_sums = allocs.sum(axis=1, keepdims=True)

    allocs = allocs / row_sums

    return allocs


def optimize_allocations(model, n_trials, seed=7):

    rng = np.random.default_rng(seed)

    allocs = sample_feasible_allocations(n_trials, rng)

    allocs_df = pd.DataFrame(allocs, columns=FEATURE_COLS)
    preds = model.predict(allocs_df)

    best_idx = np.argmax(preds)

    best_alloc = pd.Series(allocs[best_idx], index=FEATURE_COLS)

    best_pred = preds[best_idx]

    return best_alloc, best_pred


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=50000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=7
    )

    args = parser.parse_args()

    model = train_model(random_state=args.seed)

    best_alloc, best_pred = optimize_allocations(
        model,
        n_trials=args.trials,
        seed=args.seed
    )

    print(f"=== Optimal Allocation (best of {args.trials:,} trials) ===")

    for col in FEATURE_COLS:
        label = PRETTY_NAMES.get(col, col)
        print(f"{label:8s}: {best_alloc[col]*100:.1f}%")

    print()
    print("Predicted Wins:", round(best_pred, 2))

    if not np.isclose(best_alloc.sum(), 1):
        print("WARNING allocation does not sum to 1")

    OUT_BEST.parent.mkdir(parents=True, exist_ok=True)

    out_df = best_alloc.to_frame(name="allocation").reset_index()

    out_df.columns = ["feature", "allocation"]

    out_df["pretty_name"] = out_df["feature"].map(PRETTY_NAMES)

    out_df["predicted_wins"] = best_pred

    out_df.to_csv(OUT_BEST, index=False)

    print()
    print("Saved best allocation to:", OUT_BEST)


if __name__ == "__main__":
    main()