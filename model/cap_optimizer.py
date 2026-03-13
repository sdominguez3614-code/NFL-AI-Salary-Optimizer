from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class OptimizationResult:
    team_scores: pd.DataFrame          # one row per team-season with efficiency score
    position_roi: pd.DataFrame         # ROI by position group
    league_benchmarks: pd.Series       # avg cap % by position group


def compute_position_roi(df: pd.DataFrame, cap_cols: list[str], outcome_col: str = "wins") -> pd.DataFrame:
    """
    Compute a simple ROI metric per position group:
      ROI(position) = corr(cap_pct, outcome) / avg(cap_pct)
    This is a rough, interpretable signal: how much spending relates to winning,
    normalized by how much is typically spent.
    """
    rows = []
    for c in cap_cols:
        # Correlation can be NaN if too few rows; fill with 0 in that case.
        corr = df[[c, outcome_col]].corr().iloc[0, 1]
        if pd.isna(corr):
            corr = 0.0
        avg = float(df[c].mean())
        roi = corr / avg if avg > 0 else 0.0
        rows.append({"position": c, "avg_cap_pct": avg, "corr_with_wins": corr, "roi": roi})

    out = pd.DataFrame(rows).sort_values("roi", ascending=False).reset_index(drop=True)
    return out


def score_team_efficiency(df: pd.DataFrame, cap_cols: list[str], roi_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score each team-season using ROI-weighted spending:
      efficiency_score = sum(cap_pct * normalized_roi)
    Normalize ROI so scores are stable and interpretable.
    """
    roi_map = roi_df.set_index("position")["roi"].to_dict()
    weights = pd.Series({c: roi_map.get(c, 0.0) for c in cap_cols})

    # Normalize weights to sum of absolute values = 1 (avoids blow-ups)
    denom = float(weights.abs().sum())
    if denom == 0:
        norm_w = weights * 0.0
    else:
        norm_w = weights / denom

    scored = df.copy()
    scored["efficiency_score"] = 0.0
    for c in cap_cols:
        scored["efficiency_score"] += scored[c] * float(norm_w[c])

    # Helpful diagnostic columns: how far from league average
    league_avg = df[cap_cols].mean()
    for c in cap_cols:
        scored[f"{c}_vs_avg"] = scored[c] - float(league_avg[c])

    keep_cols = ["team", "season", "wins", "point_diff", "efficiency_score"] + [f"{c}_vs_avg" for c in cap_cols]
    return scored[keep_cols].sort_values(["season", "efficiency_score"], ascending=[True, False]).reset_index(drop=True)


def run_optimizer(df: pd.DataFrame, cap_cols: list[str]) -> OptimizationResult:
    league_benchmarks = df[cap_cols].mean().sort_values(ascending=False)
    roi_df = compute_position_roi(df, cap_cols=cap_cols, outcome_col="wins")
    team_scores = score_team_efficiency(df, cap_cols=cap_cols, roi_df=roi_df)
    return OptimizationResult(team_scores=team_scores, position_roi=roi_df, league_benchmarks=league_benchmarks)