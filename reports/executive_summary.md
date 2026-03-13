# NFL AI Salary Optimizer Report

## What this is
Proof-of-concept ML + optimization pipeline using fabricated NFL-style salary cap allocation data.

## Baseline vs Optimal (Model Predicted)
- Baseline predicted wins: **8.21**
- Optimal predicted wins: **10.18**
- Delta: **+1.97 wins**

## Optimal Allocation
- QB: 0.162
- RB: 0.114
- WR/TE: 0.192
- OL: 0.221
- DL/EDGE: 0.149
- LB: 0.041
- CB: 0.049
- S: 0.060
- ST: 0.012
- MISC: 0.000

## Key Drivers (Feature Importance)
- qb_pct: 0.310
- ol_pct: 0.105
- cb_pct: 0.098
- wrte_pct: 0.095
- s_pct: 0.089
- dledge_pct: 0.087
- lb_pct: 0.078
- rb_pct: 0.070
- st_pct: 0.069
- misc_pct: 0.000

## Files generated
- `reports/feature_importance.png`
- `reports/feature_importance.csv`
- `reports/top_scenarios.csv`
- `reports/baseline_vs_optimal.csv`
