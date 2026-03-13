from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import pandas as pd


@dataclass(frozen=True)
class PromptPaths:
    prompt_json: Path
    prompt_md: Path


def build_agent_prompt(
    team_scores: pd.DataFrame,
    position_roi: pd.DataFrame,
    league_benchmarks: pd.Series,
    team: str,
    season: int,
    out_dir: str | Path = "handoff",
    goal: str = "maximize_wins",
    max_shift_pct: float = 0.03,
) -> PromptPaths:
    """
    Writes:
      - handoff/agent_prompt.json (structured)
      - handoff/agent_prompt.md (copy/paste to ChatGPT)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    team = team.upper().strip()

    row = team_scores.loc[(team_scores["team"] == team) & (team_scores["season"] == season)]
    if row.empty:
        raise ValueError(f"No team-season found for team={team}, season={season}")

    row = row.iloc[0].to_dict()

    # Identify biggest over/under spends vs league average using *_vs_avg columns
    vs_cols = [c for c in team_scores.columns if c.endswith("_vs_avg")]
    deviations = {c.replace("_vs_avg", ""): float(row[c]) for c in vs_cols}
    biggest_under = sorted(deviations.items(), key=lambda x: x[1])[:3]   # most negative
    biggest_over = sorted(deviations.items(), key=lambda x: x[1], reverse=True)[:3]

    roi_top = position_roi.sort_values("roi", ascending=False).head(5)[["position", "roi", "corr_with_wins", "avg_cap_pct"]]
    roi_bottom = position_roi.sort_values("roi", ascending=True).head(5)[["position", "roi", "corr_with_wins", "avg_cap_pct"]]

    prompt_obj = {
        "team": team,
        "season": season,
        "goal": goal,
        "constraints": {
            "max_shift_pct_per_position": max_shift_pct,
            "total_delta_must_sum_to": 0.0,
            "allowed_positions": [p.replace("_pct", "") for p in league_benchmarks.index.tolist()],
            "note": "Deltas are in proportion points (e.g., +0.02 = +2%). Keep within max_shift_pct per position."
        },
        "current": {
            "wins": int(row["wins"]),
            "point_diff": int(row["point_diff"]),
            "efficiency_score": float(row["efficiency_score"]),
            "league_benchmarks_cap_pct": league_benchmarks.to_dict(),
            "biggest_underspends_vs_avg": [{"position": k, "delta": v} for k, v in biggest_under],
            "biggest_overspends_vs_avg": [{"position": k, "delta": v} for k, v in biggest_over],
        },
        "position_roi_summary": {
            "top_positions_by_roi": roi_top.to_dict(orient="records"),
            "bottom_positions_by_roi": roi_bottom.to_dict(orient="records"),
        },
        "required_output_format": {
            "team": team,
            "season": season,
            "scenarios": [
                {
                    "name": "Conservative",
                    "moves": [{"position": "dlEDGE", "delta_pct": 0.02}, {"position": "rb", "delta_pct": -0.02}],
                    "rationale": "Explain tradeoffs briefly"
                }
            ]
        }
    }

    prompt_json_path = out_dir / "agent_prompt.json"
    prompt_md_path = out_dir / "agent_prompt.md"

    prompt_json_path.write_text(json.dumps(prompt_obj, indent=2), encoding="utf-8")

    # Make a copy/paste-friendly markdown prompt
    md = []
    md.append("# NFL Cap Allocation Strategy Agent Prompt\n")
    md.append("You are an assistant helping generate cap reallocation scenarios across position groups.\n")
    md.append("## Rules\n")
    md.append(f"- Provide **3 scenarios**: Conservative, Balanced, Aggressive\n")
    md.append(f"- Each scenario has `moves` with `position` and `delta_pct`\n")
    md.append(f"- Each move must be within ±{max_shift_pct:.2f}\n")
    md.append("- Total of all `delta_pct` across moves must sum to **0.00** per scenario\n")
    md.append("- Use only allowed positions listed below\n")
    md.append("- Output **ONLY valid JSON** matching the schema\n")

    md.append("\n## Allowed positions\n")
    md.append(", ".join([p.replace("_pct", "") for p in league_benchmarks.index.tolist()]))

    md.append("\n\n## Team snapshot\n")
    md.append(f"- Team: {team}\n- Season: {season}\n- Wins: {row['wins']}\n- Point diff: {row['point_diff']}\n- Efficiency score: {row['efficiency_score']:.6f}\n")

    md.append("\n## Biggest deviations vs league average (cap %)\n")
    md.append("Underspends:\n")
    for k, v in biggest_under:
        md.append(f"- {k}: {v:+.3f}\n")
    md.append("Overspends:\n")
    for k, v in biggest_over:
        md.append(f"- {k}: {v:+.3f}\n")

    md.append("\n## Position ROI summary (wins relationship)\nTop ROI:\n")
    for _, r in roi_top.iterrows():
        md.append(f"- {r['position']}: roi={r['roi']:.3f}, corr={r['corr_with_wins']:.3f}, avg={r['avg_cap_pct']:.3f}\n")
    md.append("Bottom ROI:\n")
    for _, r in roi_bottom.iterrows():
        md.append(f"- {r['position']}: roi={r['roi']:.3f}, corr={r['corr_with_wins']:.3f}, avg={r['avg_cap_pct']:.3f}\n")

    md.append("\n## Output JSON schema (MUST match)\n")
    md.append("```json\n")
    md.append(json.dumps(prompt_obj["required_output_format"], indent=2))
    md.append("\n```\n")

    prompt_md_path.write_text("".join(md), encoding="utf-8")

    return PromptPaths(prompt_json=prompt_json_path, prompt_md=prompt_md_path)