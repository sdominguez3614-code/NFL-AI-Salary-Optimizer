from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

CAP_COLS = ["qb_pct", "rb_pct", "wrte_pct", "ol_pct", "dledge_pct", "lb_pct", "cb_pct", "s_pct", "st_pct", "misc_pct"]
OUTCOME_COLS = ["wins", "point_diff"]
ID_COLS = ["team", "season"]

@dataclass(frozen=True)
class LoadResult:
    df: pd.DataFrame
    cap_cols: list[str]

def load_team_season_data(csv_path: str | Path) -> LoadResult:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find data file: {csv_path}")

    df = pd.read_csv(csv_path)

    required = set(ID_COLS + CAP_COLS + OUTCOME_COLS)
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["team"] = df["team"].astype(str).str.upper().str.strip()
    df["season"] = df["season"].astype(int)

    if (df[CAP_COLS] < 0).any().any():
        bad = df.loc[(df[CAP_COLS] < 0).any(axis=1), ID_COLS]
        raise ValueError(f"Found negative cap % values for rows:\n{bad}")

    cap_sum = df[CAP_COLS].sum(axis=1)
    tol = 0.02
    bad_sum = df.loc[(cap_sum < (1 - tol)) | (cap_sum > (1 + tol)), ID_COLS].copy()
    if len(bad_sum) > 0:
        bad_sum["cap_sum"] = cap_sum.loc[bad_sum.index]
        raise ValueError(
            "Cap % columns must sum to ~1.0 for each row (tolerance ±0.02). "
            "Bad rows:\n" + bad_sum.to_string(index=False)
        )

    if (df["wins"] < 0).any() or (df["wins"] > 17).any():
        bad = df.loc[(df["wins"] < 0) | (df["wins"] > 17), ID_COLS + ["wins"]]
        raise ValueError(f"Wins outside expected range 0..17:\n{bad}")

    return LoadResult(df=df, cap_cols=CAP_COLS)