from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    new_row: dict
    notes: str


def apply_moves_to_cap_row(cap_row: dict, moves: list[dict]) -> dict:
    """
    cap_row keys are like 'qb_pct', 'ol_pct', etc.
    moves use position names like 'qb', 'ol', 'dledge', 'misc', etc. (no _pct).
    """
    updated = dict(cap_row)

    for m in moves:
        pos = str(m["position"]).strip().lower()
        delta = float(m["delta_pct"])
        key = f"{pos}_pct"
        if key not in updated:
            raise KeyError(f"Position key not found in cap row: {key}")
        updated[key] = float(updated[key]) + delta

    # Re-normalize misc_pct to keep total at 1.0 if misc exists
    pct_cols = [k for k in updated.keys() if k.endswith("_pct")]
    total = sum(float(updated[k]) for k in pct_cols)
    if "misc_pct" in updated:
        updated["misc_pct"] = float(updated["misc_pct"]) + (1.0 - total)

    return updated