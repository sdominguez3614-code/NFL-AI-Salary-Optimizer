import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

CAP_PATH = "data/fabricated/team_season_cap_data.csv"
Y_PATH = "data/fabricated/team_season_outcomes_fabricated.csv"

FEATURE_COLS = [
    "qb_pct","rb_pct","wrte_pct","ol_pct","dledge_pct",
    "lb_pct","cb_pct","s_pct","st_pct","misc_pct"
]

REPORT_DIR = "reports"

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
    "misc_pct":   (0.00, 0.00),
}

PRETTY = {
    "qb_pct": "QB",
    "rb_pct": "RB",
    "wrte_pct": "WR/TE",
    "ol_pct": "OL",
    "dledge_pct": "DL/EDGE",
    "lb_pct": "LB",
    "cb_pct": "CB",
    "s_pct": "S",
    "st_pct": "ST",
    "misc_pct": "MISC",
}


def train_model(df, random_state=7):
    X = df[FEATURE_COLS]
    y = df["wins"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=3
    )
    model.fit(X_train, y_train)
    return model


def sample_feasible_allocations(n, rng):
    mins = np.array([RANGES[c][0] for c in FEATURE_COLS], dtype=float)
    maxs = np.array([RANGES[c][1] for c in FEATURE_COLS], dtype=float)

    fixed = np.isclose(mins, maxs)
    free = ~fixed

    fixed_sum = float(mins[fixed].sum())
    target = 1.0 - fixed_sum

    free_mins = mins[free]
    free_maxs = maxs[free]

    if free_mins.sum() > target:
        raise ValueError("Min bounds too high to fit into 1.0 total.")
    if free_maxs.sum() < target:
        raise ValueError("Max bounds too low to reach 1.0 total.")

    slack_caps = free_maxs - free_mins
    slack_total = target - free_mins.sum()

    allocs = np.zeros((n, len(FEATURE_COLS)), dtype=float)
    allocs[:, fixed] = mins[fixed]

    for i in range(n):
        w = rng.dirichlet(np.ones(len(free_mins)))
        extra = w * slack_total
        extra = np.minimum(extra, slack_caps)
        allocs[i, free] = free_mins + extra

    allocs = allocs / allocs.sum(axis=1, keepdims=True)
    return allocs


def optimize(model, trials=50000, seed=7, top_k=5):
    rng = np.random.default_rng(seed)
    allocs = sample_feasible_allocations(trials, rng)
    allocs_df = pd.DataFrame(allocs, columns=FEATURE_COLS)

    preds = model.predict(allocs_df)

    top_idx = np.argsort(preds)[::-1][:top_k]
    top_allocs = allocs_df.iloc[top_idx].copy()
    top_allocs["predicted_wins"] = preds[top_idx]

    best_alloc = top_allocs.iloc[0][FEATURE_COLS]
    best_pred = float(top_allocs.iloc[0]["predicted_wins"])
    return best_alloc, best_pred, top_allocs


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)

    cap = pd.read_csv(CAP_PATH)
    outcomes = pd.read_csv(Y_PATH)
    df = cap.merge(outcomes, on=["team", "season"], how="inner")

    model = train_model(df, random_state=7)

    baseline_alloc = df[FEATURE_COLS].mean()
    baseline_pred = float(model.predict(pd.DataFrame([baseline_alloc], columns=FEATURE_COLS))[0])

    best_alloc, best_pred, top_allocs = optimize(model, trials=50000, seed=7, top_k=5)

    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    importance.to_csv(f"{REPORT_DIR}/feature_importance.csv")

    plt.figure(figsize=(8, 5))
    importance.plot(kind="bar")
    plt.title("Feature Importance: Salary Allocation → Predicted Wins")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/feature_importance.png")
    plt.close()

    top_allocs.to_csv(f"{REPORT_DIR}/top_scenarios.csv", index=False)

    comp = pd.DataFrame({
        "feature": FEATURE_COLS,
        "pretty_name": [PRETTY[c] for c in FEATURE_COLS],
        "baseline": [baseline_alloc[c] for c in FEATURE_COLS],
        "optimal": [best_alloc[c] for c in FEATURE_COLS],
    })
    comp["delta"] = comp["optimal"] - comp["baseline"]
    comp["baseline_predicted_wins"] = baseline_pred
    comp["optimal_predicted_wins"] = best_pred
    comp.to_csv(f"{REPORT_DIR}/baseline_vs_optimal.csv", index=False)

    with open(f"{REPORT_DIR}/executive_summary.md", "w", encoding="utf-8") as f:
        f.write("# NFL AI Salary Optimizer Report\n\n")
        f.write("## What this is\n")
        f.write("Proof-of-concept ML + optimization pipeline using fabricated NFL-style salary cap allocation data.\n\n")

        f.write("## Baseline vs Optimal (Model Predicted)\n")
        f.write(f"- Baseline predicted wins: **{baseline_pred:.2f}**\n")
        f.write(f"- Optimal predicted wins: **{best_pred:.2f}**\n")
        f.write(f"- Delta: **{(best_pred - baseline_pred):+.2f} wins**\n\n")

        f.write("## Optimal Allocation\n")
        for c in FEATURE_COLS:
            f.write(f"- {PRETTY[c]}: {best_alloc[c]:.3f}\n")
        f.write("\n")

        f.write("## Key Drivers (Feature Importance)\n")
        for pos, val in importance.items():
            f.write(f"- {pos}: {val:.3f}\n")
        f.write("\n")

        f.write("## Files generated\n")
        f.write("- `reports/feature_importance.png`\n")
        f.write("- `reports/feature_importance.csv`\n")
        f.write("- `reports/top_scenarios.csv`\n")
        f.write("- `reports/baseline_vs_optimal.csv`\n")

    print("✅ Report generated in /reports")
    print("Open: reports/executive_summary.md")


if __name__ == "__main__":
    main()