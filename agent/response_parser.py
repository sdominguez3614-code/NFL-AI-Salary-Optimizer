from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParsedScenario:
    name: str
    moves: list[dict]
    rationale: str


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def parse_and_validate_agent_response(
    response_text: str,
    allowed_positions: list[str],
    max_shift: float,
) -> dict:
    """
    Validates agent JSON response:
    - JSON parseable
    - has team, season, scenarios
    - 3 scenarios recommended (not strictly required but expected)
    - each scenario moves sum to ~0
    - each move within +/- max_shift
    - positions are allowed
    Returns parsed object (dict).
    """
    try:
        obj = json.loads(response_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Agent response is not valid JSON: {e}") from e

    if "scenarios" not in obj or not isinstance(obj["scenarios"], list):
        raise ValueError("Agent JSON must include a list field: scenarios")

    if len(obj["scenarios"]) == 0:
        raise ValueError("scenarios list is empty")

    allowed = set([p.lower() for p in allowed_positions])

    for s in obj["scenarios"]:
        if "name" not in s or "moves" not in s:
            raise ValueError("Each scenario must include fields: name, moves")
        if not isinstance(s["moves"], list) or len(s["moves"]) == 0:
            raise ValueError("Each scenario must have a non-empty moves list")

        total = 0.0
        for m in s["moves"]:
            if "position" not in m or "delta_pct" not in m:
                raise ValueError("Each move must include: position, delta_pct")
            pos = str(m["position"]).strip().lower()
            if pos not in allowed:
                raise ValueError(f"Invalid position '{m['position']}'. Allowed: {sorted(list(allowed))}")
            if not _is_number(m["delta_pct"]):
                raise ValueError(f"delta_pct must be a number. Got: {m['delta_pct']}")
            delta = float(m["delta_pct"])
            if abs(delta) > max_shift + 1e-9:
                raise ValueError(f"Move delta_pct {delta:+.3f} exceeds max_shift ±{max_shift:.3f}")
            total += delta

        if abs(total) > 1e-6:
            raise ValueError(f"Scenario '{s['name']}' deltas must sum to 0.00. Got {total:+.6f}")

        # Fill missing rationale gracefully
        if "rationale" not in s:
            s["rationale"] = ""

    return obj


def save_agent_response_json(obj: dict, out_path: str | Path = "handoff/agent_response.json") -> Path:
    out_path = Path(out_path)
    out_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return out_path