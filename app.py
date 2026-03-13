import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

CAP_PATH = "data/fabricated/team_season_cap_data.csv"
Y_PATH = "data/fabricated/team_season_outcomes_fabricated.csv"

FEATURE_COLS = [
    "qb_pct", "rb_pct", "wrte_pct", "ol_pct", "dledge_pct",
    "lb_pct", "cb_pct", "s_pct", "st_pct", "misc_pct"
]

# Proof-of-concept bounds (good enough for demo)
# misc_pct fixed at 0.0 to match your fabricated dataset behavior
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


@st.cache_data
def load_data():
    cap = pd.read_csv(CAP_PATH)
    outcomes = pd.read_csv(Y_PATH)
    df = cap.merge(outcomes, on=["team", "season"], how="inner")
    return df, cap


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["wins"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=7,
        n_jobs=-1,
        min_samples_leaf=3
    )
    model.fit(X_train, y_train)
    return model


def sample_feasible_allocations(n: int, rng: np.random.Generator) -> np.ndarray:
    mins = np.array([RANGES[c][0] for c in FEATURE_COLS], dtype=float)
    maxs = np.array([RANGES[c][1] for c in FEATURE_COLS], dtype=float)

    fixed = np.isclose(mins, maxs)
    free = ~fixed

    fixed_sum = float(mins[fixed].sum())
    if fixed_sum > 1.0:
        raise ValueError("Fixed allocations sum to > 1. Check RANGES.")

    target = 1.0 - fixed_sum

    free_mins = mins[free]
    free_maxs = maxs[free]

    if free_mins.sum() > target:
        raise ValueError("Min bounds too high to fit into total cap.")
    if free_maxs.sum() < target:
        raise ValueError("Max bounds too low to reach total cap.")

    slack_caps = free_maxs - free_mins
    slack_total = target - free_mins.sum()

    allocs = np.zeros((n, len(FEATURE_COLS)), dtype=float)
    allocs[:, fixed] = mins[fixed]

    # Feasible sampler (good enough for demo)
    for i in range(n):
        w = rng.dirichlet(np.ones(len(free_mins)))
        extra = w * slack_total
        extra = np.minimum(extra, slack_caps)
        allocs[i, free] = free_mins + extra

    # normalize (floating safety)
    allocs = allocs / allocs.sum(axis=1, keepdims=True)
    return allocs


def optimize(model, trials: int, seed: int, top_k: int = 10):
    rng = np.random.default_rng(seed)

    allocs = sample_feasible_allocations(trials, rng)
    allocs_df = pd.DataFrame(allocs, columns=FEATURE_COLS)

    preds = model.predict(allocs_df)

    best_idx = int(np.argmax(preds))
    best_alloc = allocs_df.iloc[best_idx]
    best_pred = float(preds[best_idx])

    top_idx = np.argsort(preds)[::-1][:top_k]
    top_df = allocs_df.iloc[top_idx].copy()
    top_df["predicted_wins"] = preds[top_idx]

    return best_alloc, best_pred, top_df


def pretty_allocation_table(s: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({
        "Position": [PRETTY[c] for c in FEATURE_COLS],
        "Allocation %": [(float(s[c]) * 100.0) for c in FEATURE_COLS],
    })
    out["Allocation %"] = out["Allocation %"].round(1).astype(str) + "%"
    return out


def feature_importance_table(model) -> pd.DataFrame:
    imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    out = pd.DataFrame({
        "Feature": imp.index,
        "Position": [PRETTY.get(x, x) for x in imp.index],
        "Importance": imp.values
    })
    out["Importance"] = out["Importance"].round(3)
    return out


def main():
    st.set_page_config(page_title="NFL AI Salary Optimizer", layout="wide")
    st.title("NFL AI Salary Optimizer (Demo)")
    st.caption("Proof-of-concept ML + optimization on fabricated cap allocation data")

    # Sidebar controls
    st.sidebar.header("Controls")
    st.sidebar.write("Pick a Team + Season, then optimize the allocation.")
    st.sidebar.divider()

    try:
        df, cap = load_data()
        model = train_model(df)
    except Exception as e:
        st.error("Failed to load data or train model.")
        st.exception(e)
        return

    teams = sorted(cap["team"].unique().tolist())
    seasons = sorted(cap["season"].unique().tolist())

    team = st.sidebar.selectbox("Team", teams)
    season = st.sidebar.selectbox("Season", seasons)

    trials = st.sidebar.slider("Optimizer trials", 5000, 200000, 50000, 5000)
    seed = st.sidebar.number_input("Random seed", min_value=1, max_value=999999, value=7, step=1)

    if st.sidebar.button("Demo Mode (fast)"):
        trials = 10000

    st.sidebar.divider()
    st.sidebar.write("Tip: Higher trials usually finds better allocations.")

    # Session state to persist results across tabs
    if "results" not in st.session_state:
        st.session_state.results = None

    # Get current allocation
    row = cap[(cap["team"] == team) & (cap["season"] == season)]
    if row.empty:
        st.error("No cap row found for that team/season.")
        return

    current_alloc = row.iloc[0][FEATURE_COLS].astype(float)
    current_pred = float(model.predict(pd.DataFrame([current_alloc], columns=FEATURE_COLS))[0])

    # Tabs
    tab1, tab2, tab3 = st.tabs(["Dashboard", "Scenarios", "Model Insights"])

    with tab1:
        left, right = st.columns(2)

        with left:
            st.subheader("Current Allocation")
            st.dataframe(pretty_allocation_table(current_alloc), use_container_width=True)

        with right:
            st.subheader("Current Prediction")
            st.metric("Predicted Wins (Current)", f"{current_pred:.2f}")
            st.write("")

            if st.button("Find Best Allocation"):
                try:
                    with st.spinner("Optimizing..."):
                        best_alloc, best_pred, top_df = optimize(
                            model=model,
                            trials=int(trials),
                            seed=int(seed),
                            top_k=10
                        )

                    st.session_state.results = {
                        "best_alloc": best_alloc,
                        "best_pred": best_pred,
                        "top_df": top_df,
                        "current_pred": current_pred
                    }

                    st.success("Optimization complete")
                except Exception as e:
                    st.error("Optimizer failed.")
                    st.exception(e)

        st.divider()

        if st.session_state.results is not None:
            best_alloc = st.session_state.results["best_alloc"]
            best_pred = st.session_state.results["best_pred"]
            cur_pred = st.session_state.results["current_pred"]

            c1, c2 = st.columns(2)

            with c1:
                st.subheader("Recommended Allocation")
                st.dataframe(pretty_allocation_table(best_alloc), use_container_width=True)
                st.metric("Predicted Wins (Optimal)", f"{best_pred:.2f}")

            with c2:
                st.subheader("Win Comparison")
                chart_df = pd.DataFrame(
                    {"Scenario": ["Current", "Optimal"], "Predicted Wins": [cur_pred, best_pred]}
                ).set_index("Scenario")
                st.bar_chart(chart_df)
                st.metric("Delta Wins", f"{(best_pred - cur_pred):+.2f}")

        else:
            st.info("Click **Find Best Allocation** to generate recommended scenarios.")

    with tab2:
        st.subheader("Top Scenarios (downloadable)")
        if st.session_state.results is None:
            st.info("Run the optimizer first in the Dashboard tab.")
        else:
            top_df = st.session_state.results["top_df"].copy()

            show_df = top_df.copy()
            for c in FEATURE_COLS:
                show_df[c] = (show_df[c] * 100).round(1)

            cols = FEATURE_COLS + ["predicted_wins"]
            show_df = show_df[cols].rename(columns={c: PRETTY.get(c, c) for c in FEATURE_COLS})
            show_df["predicted_wins"] = show_df["predicted_wins"].round(2)

            st.dataframe(show_df, use_container_width=True)

            st.download_button(
                "Download Top Scenarios CSV",
                data=top_df.to_csv(index=False).encode("utf-8"),
                file_name="top_scenarios.csv",
                mime="text/csv"
            )

    with tab3:
        st.subheader("Model Insights")
        st.write("This shows which cap allocation features mattered most in the RandomForest model.")
        imp_df = feature_importance_table(model)

        st.dataframe(imp_df, use_container_width=True)

        chart_df = imp_df.set_index("Position")[["Importance"]]
        st.bar_chart(chart_df)

        st.caption("Note: Feature importance is model-specific and intended for demo/interpretation.")

    st.caption("Built with Python, pandas, scikit-learn, and Streamlit.")


if __name__ == "__main__":
    main()