from pathlib import Path
from model.data_loader import load_team_season_data

p = Path("data/team_season_cap_data.csv")
print("CSV path:", p.resolve())
print("First 2 lines of CSV:")
print(p.read_text(encoding="utf-8").splitlines()[:2])
print()

res = load_team_season_data(p)
print("✅ Loaded rows:", len(res.df))
print(res.df[["team", "season", "wins", "point_diff"]])
print("Cap cols:", res.cap_cols)