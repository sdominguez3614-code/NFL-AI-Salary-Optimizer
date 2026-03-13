# NFL Cap Allocation Strategy Agent Prompt
You are an assistant helping generate cap reallocation scenarios across position groups.
## Rules
- Provide **3 scenarios**: Conservative, Balanced, Aggressive
- Each scenario has `moves` with `position` and `delta_pct`
- Each move must be within ±0.03
- Total of all `delta_pct` across moves must sum to **0.00** per scenario
- Use only allowed positions listed below
- Output **ONLY valid JSON** matching the schema

## Allowed positions
misc, dledge, ol, wrte, qb, cb, lb, s, rb, st

## Team snapshot
- Team: DAL
- Season: 2023
- Wins: 12
- Point diff: 194
- Efficiency score: 0.024358

## Biggest deviations vs league average (cap %)
Underspends:
- dledge_pct: -0.010
- rb_pct: -0.010
- misc_pct: -0.006
Overspends:
- wrte_pct: +0.012
- cb_pct: +0.012
- qb_pct: +0.010

## Position ROI summary (wins relationship)
Top ROI:
- ol_pct: roi=6.369, corr=0.739, avg=0.116
- cb_pct: roi=4.985, corr=0.439, avg=0.088
- wrte_pct: roi=4.664, corr=0.504, avg=0.108
- dledge_pct: roi=3.491, corr=0.489, avg=0.140
- st_pct: roi=2.939, corr=0.106, avg=0.036
Bottom ROI:
- rb_pct: roi=-9.774, corr=-0.489, avg=0.050
- lb_pct: roi=-7.889, corr=-0.600, avg=0.076
- misc_pct: roi=-1.818, corr=-0.411, avg=0.226
- s_pct: roi=0.000, corr=0.000, avg=0.060
- qb_pct: roi=0.000, corr=0.000, avg=0.100

## Output JSON schema (MUST match)
```json
{
  "team": "DAL",
  "season": 2023,
  "scenarios": [
    {
      "name": "Conservative",
      "moves": [
        {
          "position": "dlEDGE",
          "delta_pct": 0.02
        },
        {
          "position": "rb",
          "delta_pct": -0.02
        }
      ],
      "rationale": "Explain tradeoffs briefly"
    }
  ]
}
```
