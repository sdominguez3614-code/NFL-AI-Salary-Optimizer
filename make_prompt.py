from model.data_loader import load_team_season_data
from model.cap_optimizer import run_optimizer
from agent.prompt_builder import build_agent_prompt

res = load_team_season_data("data/team_season_cap_data.csv")
opt = run_optimizer(res.df, res.cap_cols)

# Choose a team from your printed list (KC, SF, DAL, NYJ, CHI)
paths = build_agent_prompt(
    team_scores=opt.team_scores,
    position_roi=opt.position_roi,
    league_benchmarks=opt.league_benchmarks,
    team="DAL",
    season=2023,
)

print("✅ Wrote prompt files:")
print("-", paths.prompt_md)
print("-", paths.prompt_json)