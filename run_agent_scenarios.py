import json
import pandas as pd

from model.data_loader import load_team_season_data
from model.cap_optimizer import run_optimizer, score_team_efficiency, compute_position_roi
from model.simulator import apply_moves_to_cap_row
from agent.response_parser import parse_and_validate_agent_response, save_agent_response_json

# Load + optimize baseline
res = load_team_season_data("data/team_season_cap_data.csv")
opt = run_optimizer(res.df, res.cap_cols)

TEAM = "DAL"
SEASON = 2023

base_row = opt.team_scores[(opt.team_scores["team"] == TEAM) & (opt.team_scores["season"] == SEASON)]
if base_row.empty:
    raise ValueError("Team/season not found in team_scores")
base_row = base_row.iloc[0]

# Allowed positions for agent (strip _pct)
allowed_positions = [c.replace("_pct", "") for c in res.cap_cols]
max_shift = 0.03

from pathlib import Path

response_path = Path("handoff/agent_response.json")
if not response_path.exists():
    raise FileNotFoundError("Missing handoff/agent_response.json. Paste ChatGPT JSON into that file first.")

response_text = response_path.read_text(encoding="utf-8")
agent_obj = parse_and_validate_agent_response(response_text, allowed_positions=allowed_positions, max_shift=max_shift)

# Re-save (normalized formatting)
save_agent_response_json(agent_obj)
print("✅ Loaded agent response from handoff/agent_response.json")

# Build scenario results
scenario_rows = []
for s in agent_obj["scenarios"]:
    name = s["name"]
    moves = s["moves"]
    rationale = s.get("rationale", "")

    # Build a cap row dict from the original dataset row (not *_vs_avg columns)
    original_df_row = res.df[(res.df["team"] == TEAM) & (res.df["season"] == SEASON)]
    original_df_row = original_df_row.iloc[0].to_dict()

    cap_only = {k: original_df_row[k] for k in res.cap_cols}
    updated_cap = apply_moves_to_cap_row(cap_only, moves)

    # Create a "what-if" dataframe row to score
    what_if = {
        "team": TEAM,
        "season": SEASON,
        "wins": original_df_row["wins"],           # keeping outcomes fixed for now
        "point_diff": original_df_row["point_diff"]
    }
    what_if.update(updated_cap)

    scenario_rows.append({"scenario": name, "rationale": rationale, **updated_cap})

what_if_df = pd.DataFrame(scenario_rows)

# Score scenarios using same ROI table
roi_df = compute_position_roi(res.df, cap_cols=res.cap_cols, outcome_col="wins")
scored = score_team_efficiency(
    df=pd.concat([res.df[["team","season","wins","point_diff"] + res.cap_cols], what_if_df.assign(team=TEAM, season=SEASON, wins=base_row["wins"], point_diff=base_row["point_diff"])], ignore_index=True),
    cap_cols=res.cap_cols,
    roi_df=roi_df
)

# Extract scenario scores
scenario_scores = scored[scored["team"] == TEAM].tail(len(agent_obj["scenarios"]))[["team","season","wins","point_diff","efficiency_score"]].reset_index(drop=True)
scenario_scores.insert(0, "scenario", [s["name"] for s in agent_obj["scenarios"]])

print("\n=== Scenario efficiency scores (higher is better) ===")
print(scenario_scores)

# Save outputs
scenario_scores.to_csv("reports/scenario_scores.csv", index=False)
print("\n✅ Saved: reports/scenario_scores.csv")
print("✅ Saved: handoff/agent_response.json")