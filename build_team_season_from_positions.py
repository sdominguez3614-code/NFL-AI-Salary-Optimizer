# build_team_season_from_positions.py
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd


# --- Paths (run from project root) ---
POSITIONS_DIR = Path("data/raw/kaggle_positions")
CAP_PATH = Path("data/Reference/nfl_salary_cap_by_year.csv")
OUT_PATH = Path("data/team_season_cap_data.csv")

# --- Flexible column candidates ---
TEAM_COL_CANDIDATES = ["team", "tm", "franchise"]
SEASON_COL_CANDIDATES = ["year_signed", "season", "year", "yr"]

VALUE_COL_CANDIDATES = ["value", "contract_value", "total_value"]
YEARS_COL_CANDIDATES = ["years", "yrs", "contract_years"]

APY_COL = "apy"
GENERIC_SALARY_COL_CANDIDATES = ["salary", "cap_hit", "base_salary"]

FINAL_CAP_COLS = [
    "qb_pct",
    "rb_pct",
    "wrte_pct",
    "ol_pct",
    "dledge_pct",
    "lb_pct",
    "cb_pct",
    "s_pct",
    "st_pct",
    "misc_pct",
]


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


def norm_token(x: str) -> str:
    x = str(x).strip().lower()
    x = re.sub(r"[^a-z0-9]+", "_", x)
    return x.strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
    return df


def find_first_existing_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    colset = set(cols)
    for c in candidates:
        if c in colset:
            return c
    return None


def to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def token_to_group(token: str) -> str:
    t = norm_token(token)

    qb_tokens: Set[str] = {"qb", "quarterback", "quarterbacks"}
    rb_tokens: Set[str] = {"rb", "running_back", "running_back_s", "running_backs", "runningback", "fullback"}
    wr_tokens: Set[str] = {"wr", "wide_receiver", "wide_receivers", "wide_receiver_s"}
    te_tokens: Set[str] = {"te", "tight_end", "tight_ends", "tight_end_s"}
    wrte_tokens: Set[str] = {"wrte", "wr_te"}

    ol_tokens: Set[str] = {
        "c", "center", "centers",
        "g", "guard", "guards",
        "t", "tackle", "tackles",
        "og", "ot", "ol", "offensive_line",
        "left_guard", "right_guard", "left_tackle", "right_tackle",
    }

    dledge_tokens: Set[str] = {
        "edge", "edge_rusher",
        "de", "dt", "dl", "dline", "defensive_line",
        "defensive_end", "defensive_tackle",
        "interior_defensive_line",
    }

    lb_tokens: Set[str] = {"lb", "ilb", "olb", "linebacker", "linebackers"}
    cb_tokens: Set[str] = {"cb", "corner", "corners", "cornerback", "cornerbacks"}
    s_tokens: Set[str] = {"s", "fs", "ss", "safety", "safeties"}
    st_tokens: Set[str] = {"k", "p", "st", "kicker", "punter", "long_snapper"}

    if t in qb_tokens:
        return "qb_pct"
    if t in rb_tokens:
        return "rb_pct"
    if t in wr_tokens or t in te_tokens or t in wrte_tokens:
        return "wrte_pct"
    if t in ol_tokens:
        return "ol_pct"
    if t in dledge_tokens:
        return "dledge_pct"
    if t in lb_tokens:
        return "lb_pct"
    if t in cb_tokens:
        return "cb_pct"
    if t in s_tokens:
        return "s_pct"
    if t in st_tokens:
        return "st_pct"

    die(
        f"Unmappable position token '{token}' (normalized '{t}'). "
        f"Add it to token_to_group()."
    )
    return "misc_pct"  # unreachable


def read_position_file(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)
    die(f"Unsupported file extension '{path.suffix}' for file: {path}")
    return pd.DataFrame()  # unreachable


def read_cap_table(cap_path: Path) -> Dict[int, float]:
    cap_df = pd.read_csv(cap_path)
    cap_df = normalize_columns(cap_df)

    season_col = find_first_existing_col(list(cap_df.columns), ["season", "year", "yr"])
    cap_col = find_first_existing_col(
        list(cap_df.columns),
        ["cap", "salary_cap", "cap_amount", "league_cap", "salarycap"],
    )
    if season_col is None or cap_col is None:
        die(
            f"Could not detect season/cap columns in cap table '{cap_path}'. "
            f"Found columns: {list(cap_df.columns)}"
        )

    cap_df["season"] = to_numeric(cap_df[season_col]).astype("Int64")
    cap_df["cap"] = to_numeric(cap_df[cap_col])
    cap_df = cap_df.dropna(subset=["season", "cap"])
    cap_df["season"] = cap_df["season"].astype(int)
    cap_df = cap_df.sort_values("season").drop_duplicates(subset=["season"], keep="last")
    return dict(zip(cap_df["season"], cap_df["cap"]))


def detect_team_season_salary(df: pd.DataFrame, filename: str) -> Tuple[str, str, pd.Series]:
    cols = list(df.columns)

    team_col = find_first_existing_col(cols, TEAM_COL_CANDIDATES)
    season_col = find_first_existing_col(cols, SEASON_COL_CANDIDATES)

    if team_col is None or season_col is None:
        die(
            f"Missing required team/season columns in '{filename}'. "
            f"Found columns: {cols}. "
            f"Team candidates: {TEAM_COL_CANDIDATES}, Season candidates: {SEASON_COL_CANDIDATES}"
        )

    salary: Optional[pd.Series] = None

    # Prefer APY
    if APY_COL in df.columns:
        salary = to_numeric(df[APY_COL])

    # Else value/years
    if salary is None:
        value_col = find_first_existing_col(cols, VALUE_COL_CANDIDATES)
        years_col = find_first_existing_col(cols, YEARS_COL_CANDIDATES)
        if value_col is not None and years_col is not None:
            val = to_numeric(df[value_col])
            yrs = to_numeric(df[years_col])
            salary = val / yrs

    # Else generic salary column
    if salary is None:
        sal_col = find_first_existing_col(cols, GENERIC_SALARY_COL_CANDIDATES)
        if sal_col is not None:
            salary = to_numeric(df[sal_col])

    if salary is None:
        die(
            f"Could not detect salary in '{filename}'. "
            f"Tried '{APY_COL}', value/years ({VALUE_COL_CANDIDATES}/{YEARS_COL_CANDIDATES}), "
            f"or generic salary ({GENERIC_SALARY_COL_CANDIDATES}). "
            f"Available columns: {cols}"
        )

    return team_col, season_col, salary


def main() -> None:
    # 1) Robust existence checks
    if not POSITIONS_DIR.exists() or not POSITIONS_DIR.is_dir():
        die(f"Expected positions directory not found: {POSITIONS_DIR.resolve()}")

    if not CAP_PATH.exists() or not CAP_PATH.is_file():
        die(f"Expected salary cap CSV not found: {CAP_PATH.resolve()}")

    files = sorted([p for p in POSITIONS_DIR.iterdir() if p.is_file()])
    if not files:
        die(f"No files found in positions directory: {POSITIONS_DIR.resolve()}")

    files = [p for p in files if p.suffix.lower() in (".csv", ".xlsx", ".xls")]
    if not files:
        die(f"No .csv or .xlsx/.xls files found in: {POSITIONS_DIR.resolve()}")

    # 2) Read cap table
    cap_map = read_cap_table(CAP_PATH)

    long_rows: List[pd.DataFrame] = []
    missing_cap_seasons: Set[int] = set()

    processed = 0

    # 3) Process each position file
    for fpath in files:
        token = norm_token(fpath.stem)          # "edge-rusher" -> "edge_rusher"
        group = token_to_group(token)

        df = read_position_file(fpath)
        df = normalize_columns(df)

        team_col, season_col, salary_series = detect_team_season_salary(df, fpath.name)

        work = pd.DataFrame(
            {
                "team": df[team_col].astype(str).str.upper().str.strip(),
                "season": to_numeric(df[season_col]).astype("Int64"),
                "salary": salary_series,
            }
        ).dropna(subset=["team", "season", "salary"])

        if work.empty:
            warn(f"No usable rows after cleaning in '{fpath.name}'. Skipping.")
            processed += 1
            continue

        work["cap"] = work["season"].map(cap_map)

        miss = work.loc[work["cap"].isna(), "season"].dropna().unique().tolist()
        for s in miss:
            missing_cap_seasons.add(int(s))

        work = work.dropna(subset=["cap"])
        if work.empty:
            processed += 1
            continue

        work["cap_pct"] = work["salary"] / work["cap"]
        work = work.dropna(subset=["cap_pct"])

        work["group"] = group
        long_rows.append(work[["team", "season", "group", "cap_pct"]])

        processed += 1

    if missing_cap_seasons:
        warn(
            "Dropped rows for seasons missing from cap table: "
            + ", ".join(str(x) for x in sorted(missing_cap_seasons))
        )

    if not long_rows:
        die("No usable rows produced from position files.")

    long_df = pd.concat(long_rows, ignore_index=True)

    # 4) Aggregate to team-season-group cap % (raw, then pivot wide)
    grouped = long_df.groupby(["team", "season", "group"], as_index=False)["cap_pct"].sum()

    wide = grouped.pivot_table(
        index=["team", "season"],
        columns="group",
        values="cap_pct",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()

    # Ensure all expected columns exist
    for c in FINAL_CAP_COLS:
        if c not in wide.columns:
            wide[c] = 0.0

    # 5) Normalize allocations across known groups (Kaggle coverage is partial).
    position_cols = [c for c in FINAL_CAP_COLS if c != "misc_pct"]
    row_sum = wide[position_cols].sum(axis=1)
    nonzero = row_sum > 0

    wide.loc[nonzero, position_cols] = wide.loc[nonzero, position_cols].div(row_sum[nonzero], axis=0)
    wide["misc_pct"] = 0.0

    # Final ordering
    wide = wide[["team", "season"] + FINAL_CAP_COLS].sort_values(["season", "team"]).reset_index(drop=True)

    # 6) Save
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUT_PATH, index=False)

    # 7) Summary
    print(f"Files processed: {processed}")
    print(f"Team-season rows output: {len(wide)}")
    print(f"✅ Wrote: {OUT_PATH}")
    print("First 10 rows:")
    print(wide.head(10).to_string(index=False))


if __name__ == "__main__":
    main()