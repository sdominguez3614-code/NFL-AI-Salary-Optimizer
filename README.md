\# NFL AI Salary Optimizer (Proof of Concept)



A Python project demonstrating an end-to-end \*\*ML + optimization\*\* pipeline using \*\*fabricated NFL-style salary cap allocation data\*\*.



The app predicts team wins from cap allocation percentages by position group and searches for allocations that maximize predicted wins.



\## What This Shows

\- Data loading + feature pipeline (pandas)

\- ML training + evaluation (scikit-learn RandomForest)

\- Constrained optimization search (random + bounds)

\- Reporting outputs (CSV + charts)

\- Interactive UI (Streamlit)



\## Tech Stack

\- Python

\- pandas, numpy

\- scikit-learn

\- matplotlib

\- Streamlit



\## Project Structure

\- `data/fabricated/` fabricated inputs (cap allocations + outcomes)

\- `optimize\_cap\_allocation.py` CLI optimizer script

\- `generate\_report.py` generates report artifacts in `/reports`

\- `app.py` Streamlit dashboard



\## Run (Recommended)

Install dependencies:

```bash

py -m pip install -r requirements.txt

