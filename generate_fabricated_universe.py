from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


CAP_PATH = Path("data/Reference/nfl_salary_cap_by_year.csv")

OUT_TEAM_SEASON = Path("data/fabricated/team_season_cap_data.csv")
OUT_PLAYER_SEASON = Path("data/fabricated/player_season_salaries_fabricated.csv")
OUT_OUTCOMES = Path("data/fabricated/team_season_outcomes_fabricated.csv")

TEAMS = [
    "ARI","ATL","BAL","BUF","CAR","CHI","CIN","CLE","DAL","DEN","DET","GB","HOU","IND","JAX","KC",
    "LAC","LAR","LV","MIA","MIN","NE","NO","NYG","NYJ","PHI","PIT","SEA","SF","TB","TEN","WAS"
]

GROUP_COLS = ["qb_pct","rb_pct","wrte_pct","ol_pct","dledge_pct","lb_pct","cb_pct","s_pct","st_pct","misc_pct"]
NON_MISC_GROUPS = [c for c in GROUP_COLS if c != "misc_pct"]

# Real player names used as labels only (not real assignments/salaries)
PLAYER_POOLS = {
    "qb": [
        "Tom Brady","Patrick Mahomes","Aaron Rodgers","Josh Allen","Lamar Jackson","Joe Burrow","Justin Herbert",
        "Matthew Stafford","Russell Wilson","Drew Brees","Peyton Manning","Eli Manning","Ben Roethlisberger",
        "Dak Prescott","Kirk Cousins","Jalen Hurts","Brock Purdy","Tua Tagovailoa","Jared Goff","Baker Mayfield",
        "Cam Newton","Andrew Luck","Philip Rivers","Matt Ryan","Carson Wentz","Daniel Jones","Geno Smith",
        "Jimmy Garoppolo","Trevor Lawrence","C.J. Stroud","Caleb Williams","Bryce Young"
    ],
    "rb": [
        "Derrick Henry","Christian McCaffrey","Saquon Barkley","Nick Chubb","Alvin Kamara","Dalvin Cook",
        "Jonathan Taylor","Josh Jacobs","Ezekiel Elliott","Aaron Jones","Joe Mixon","Austin Ekeler",
        "Le'Veon Bell","Adrian Peterson","Marshawn Lynch","Todd Gurley","Jamaal Charles","LeSean McCoy",
        "Bijan Robinson","Breece Hall","Rachaad White","Tony Pollard","David Montgomery","James Conner"
    ],
    "wrte": [
        "Justin Jefferson","Ja'Marr Chase","Tyreek Hill","Davante Adams","Stefon Diggs","DeAndre Hopkins",
        "Cooper Kupp","A.J. Brown","CeeDee Lamb","Mike Evans","Keenan Allen","Amari Cooper",
        "Travis Kelce","George Kittle","Rob Gronkowski","Mark Andrews","T.J. Hockenson","Kyle Pitts",
        "Brandon Aiyuk","DK Metcalf","Chris Godwin","Terry McLaurin","Jaylen Waddle","DeVonta Smith"
    ],
    "ol": [
        "Trent Williams","Zack Martin","Jason Kelce","Lane Johnson","Quenton Nelson","Tyron Smith",
        "Andrew Whitworth","Joe Thomas","Ryan Ramczyk","David Bakhtiari","Creed Humphrey","Penei Sewell",
        "Laremy Tunsil","Tristan Wirfs","Frank Ragnow","Taylor Decker","Joel Bitonio","Alex Mack"
    ],
    "dledge": [
        "Aaron Donald","Myles Garrett","T.J. Watt","Micah Parsons","Nick Bosa","Joey Bosa","Khalil Mack",
        "Von Miller","Cameron Jordan","Chris Jones","Maxx Crosby","Danielle Hunter",
        "J.J. Watt","Aidan Hutchinson","Haason Reddick","Brian Burns","Dexter Lawrence","Quinnen Williams"
    ],
    "lb": [
        "Fred Warner","Bobby Wagner","Roquan Smith","Devin White","C.J. Mosley","Lavonte David",
        "Patrick Willis","Luke Kuechly","Darius Leonard","Matt Milano","Demario Davis","Jeremiah Owusu-Koramoah"
    ],
    "cb": [
        "Jalen Ramsey","Sauce Gardner","Patrick Surtain II","Denzel Ward","Marlon Humphrey","Xavien Howard",
        "Stephon Gilmore","Darrelle Revis","Richard Sherman","Tre'Davious White","Jaylon Johnson","Aqib Talib"
    ],
    "s": [
        "Derwin James","Minkah Fitzpatrick","Budda Baker","Jevon Holland","Tyrann Mathieu","Harrison Smith",
        "Kevin Byard","Earl Thomas","Kam Chancellor","Antoine Winfield Jr.","Jessie Bates","Justin Simmons"
    ],
    "st": [
        "Justin Tucker","Harrison Butker","Daniel Carlson","Younghoe Koo","Johnny Hekker","AJ Cole",
        "Logan Cooke","Thomas Morstead","Michael Dickson","Pat McAfee","Brandon McManus"
    ],
}

# How many fabricated players per group per team-season (keeps dataset manageable)
GROUP_PLAYER_COUNTS = {
    "qb_pct": 2,      # starter + backup
    "rb_pct": 4,
    "wrte_pct": 7,
    "ol_pct": 8,
    "dledge_pct": 7,
    "lb_pct": 5,
    "cb_pct": 5,
    "s_pct": 4,
    "st_pct": 3,
}

COL_TO_POOL = {
    "qb_pct": "qb",
    "rb_pct": "rb",
    "wrte_pct": "wrte",
    "ol_pct": "ol",
    "dledge_pct": "dledge",
    "lb_pct": "lb",
    "cb_pct": "cb",
    "s_pct": "s",
    "st_pct": "st",
}

COL_TO_GROUP = {
    "qb_pct": "qb",
    "rb_pct": "rb",
    "wrte_pct": "wrte",
    "ol_pct": "ol",
    "dledge_pct": "dledge",
    "lb_pct": "lb",
    "cb_pct": "cb",
    "s_pct": "s",
    "st_pct": "st",
}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return df

def dirichlet(k: int, alpha: float) -> List[float]:
    vals = [random.gammavariate(alpha, 1.0) for _ in range(k)]
    s = sum(vals)
    return [v / s for v in vals] if s > 0 else [1.0 / k] * k

def read_cap_map() -> Tuple[Dict[int, float], List[int]]:
    if not CAP_PATH.exists():
        raise FileNotFoundError(f"Cap table not found: {CAP_PATH.resolve()}")

    cap_df = pd.read_csv(CAP_PATH)
    cap_df = normalize_columns(cap_df)

    season_col = next((c for c in ["season","year","yr"] if c in cap_df.columns), None)
    cap_col = next((c for c in ["cap","salary_cap","cap_amount","league_cap","salarycap"] if c in cap_df.columns), None)

    if season_col is None or cap_col is None:
        raise ValueError(f"Cap table needs season+cap columns. Found: {list(cap_df.columns)}")

    cap_df["season"] = pd.to_numeric(cap_df[season_col], errors="coerce").astype("Int64")
    cap_df["cap"] = pd.to_numeric(cap_df[cap_col], errors="coerce")
    cap_df = cap_df.dropna(subset=["season","cap"])
    cap_df["season"] = cap_df["season"].astype(int)

    cap_map = dict(zip(cap_df["season"], cap_df["cap"]))
    seasons = sorted(cap_map.keys())
    return cap_map, seasons

def make_team_season_allocations(seasons: List[int], cap_map: Dict[int, float]) -> pd.DataFrame:
    rows = []
    for season in seasons:
        for team in TEAMS:
            # Choose QB tier for realism
            qb_tier = random.choices(["rookie","mid","elite"], weights=[0.30,0.50,0.20], k=1)[0]
            if qb_tier == "rookie":
                qb = random.uniform(0.03, 0.08)
            elif qb_tier == "mid":
                qb = random.uniform(0.08, 0.16)
            else:
                qb = random.uniform(0.14, 0.24)

            # Era drift (WR/QB creep later, RB slightly down later)
            era = (season - min(seasons)) / max(1, (max(seasons) - min(seasons)))
            wr_boost = 1.0 + 0.10 * era
            rb_drop = 1.0 - 0.10 * era

            rb = random.uniform(0.04, 0.10) * rb_drop
            wrte = random.uniform(0.16, 0.28) * wr_boost
            ol = random.uniform(0.18, 0.30)
            dledge = random.uniform(0.14, 0.28)
            lb = random.uniform(0.06, 0.14)
            cb = random.uniform(0.06, 0.14)
            s = random.uniform(0.05, 0.12)
            st = random.uniform(0.02, 0.06)

            vec = [qb, rb, wrte, ol, dledge, lb, cb, s, st]
            total = sum(vec)
            vec = [v / total for v in vec]

            cap = float(cap_map[season])
            row = {
                "team": team,
                "season": season,
                "qb_pct": vec[0],
                "rb_pct": vec[1],
                "wrte_pct": vec[2],
                "ol_pct": vec[3],
                "dledge_pct": vec[4],
                "lb_pct": vec[5],
                "cb_pct": vec[6],
                "s_pct": vec[7],
                "st_pct": vec[8],
                "misc_pct": 0.0,
            }

            # also store dollar allocations (helpful for demos)
            for col in NON_MISC_GROUPS:
                row[col.replace("_pct", "_$")] = round(row[col] * cap, 2)
            row["cap"] = round(cap, 2)
            row["qb_tier"] = qb_tier

            rows.append(row)

    return pd.DataFrame(rows)

def make_player_season(team_season: pd.DataFrame) -> pd.DataFrame:
    # We reuse names; to reduce repeats in a single team-season we sample without replacement per group,
    # but across teams/seasons repeats are fine for a demo.
    out = []
    for _, r in team_season.iterrows():
        team = r["team"]
        season = int(r["season"])
        cap = float(r["cap"])

        for col, k in GROUP_PLAYER_COUNTS.items():
            pool_key = COL_TO_POOL[col]
            names = random.sample(PLAYER_POOLS[pool_key], k=min(k, len(PLAYER_POOLS[pool_key])))

            group_budget = float(r[col]) * cap
            shares = dirichlet(len(names), alpha=1.6)

            for name, sh in zip(names, shares):
                salary = round(group_budget * sh, 2)
                out.append({
                    "player": name,
                    "team": team,
                    "season": season,
                    "position_group": COL_TO_GROUP[col],
                    "salary": salary,
                    "cap": cap,
                    "cap_pct": round(salary / cap, 6),
                })

    return pd.DataFrame(out)

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def make_outcomes(team_season: pd.DataFrame) -> pd.DataFrame:
    """
    Fabricate wins with a little "signal":
    - Elite QB tier slightly helps
    - Reasonable OL + DL/edge slightly helps
    - Over-investing in RB slightly hurts
    This is NOT claiming real causality; it's just to make your demo model learn something.
    """
    rows = []
    for _, r in team_season.iterrows():
        qb = float(r["qb_pct"])
        rb = float(r["rb_pct"])
        ol = float(r["ol_pct"])
        dl = float(r["dledge_pct"])
        wrte = float(r["wrte_pct"])
        season = int(r["season"])
        team = r["team"]

        qb_tier = r.get("qb_tier", "mid")

        base = 0.0
        if qb_tier == "elite":
            base += 0.35
        elif qb_tier == "rookie":
            base -= 0.10

        # "good build" heuristic around typical target ranges
        base += -2.0 * abs(ol - 0.24)
        base += -1.5 * abs(dl - 0.18)
        base += -1.0 * abs(wrte - 0.20)
        base += -1.0 * max(0.0, rb - 0.09)  # small penalty if RB too high

        # randomness
        base += random.gauss(0, 0.25)

        # convert to win probability per game, then wins over 17 games
        p = sigmoid(base)
        wins = int(round(p * 17))
        wins = max(0, min(17, wins))
        losses = 17 - wins

        made_playoffs = 1 if wins >= random.choice([9, 10, 11]) else 0

        rows.append({
            "team": team,
            "season": season,
            "wins": wins,
            "losses": losses,
            "win_pct": round(wins / 17.0, 3),
            "made_playoffs": made_playoffs,
        })

    return pd.DataFrame(rows)

def main() -> None:
    random.seed(7)  # reproducible demo universe

    cap_map, seasons = read_cap_map()

    team_season = make_team_season_allocations(seasons, cap_map)
    players = make_player_season(team_season)
    outcomes = make_outcomes(team_season)

    OUT_TEAM_SEASON.parent.mkdir(parents=True, exist_ok=True)

    team_season.to_csv(OUT_TEAM_SEASON, index=False)
    players.to_csv(OUT_PLAYER_SEASON, index=False)
    outcomes.to_csv(OUT_OUTCOMES, index=False)

    print(f"✅ Wrote: {OUT_TEAM_SEASON} (rows={len(team_season)})")
    print(f"✅ Wrote: {OUT_PLAYER_SEASON} (rows={len(players)})")
    print(f"✅ Wrote: {OUT_OUTCOMES} (rows={len(outcomes)})")
    print("Team-season preview:")
    print(team_season.head(5).to_string(index=False))
    print("Player-season preview:")
    print(players.head(5).to_string(index=False))
    print("Outcomes preview:")
    print(outcomes.head(5).to_string(index=False))

if __name__ == "__main__":
    main()