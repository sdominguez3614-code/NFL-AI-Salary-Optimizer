from model.data_loader import load_team_season_data
from model.cap_optimizer import run_optimizer

res = load_team_season_data("data/team_season_cap_data.csv")
opt = run_optimizer(res.df, res.cap_cols)

print("\n=== League average cap % by position ===")
print(opt.league_benchmarks)

print("\n=== Position ROI table ===")
print(opt.position_roi)

print("\n=== Team efficiency scores ===")
print(opt.team_scores[["team", "season", "wins", "point_diff", "efficiency_score"]])