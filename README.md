# Cookie Cats A/B Test: Should We Move the Gate?

An end-to-end A/B test analysis of the mobile game *Cookie Cats*, plus simulations of the two classic experimentation traps: **peeking** and the **novelty effect**.

## Business question
Players hit a "gate" that forces them to wait before continuing. The team tested moving the first gate from **level 30** to **level 40**. Should they ship the change?

## What's inside
| Section | What it shows |
|---|---|
| Data checks | Duplicates, missing values, sample ratio mismatch (SRM) |
| Results | 1-day and 7-day retention, z-test, 95% CI, bootstrap |
| Power analysis | Minimum detectable effect vs. sample size |
| Peeking simulation | Stopping early inflates false positives from 5% to ~20%+ |
| Novelty simulation | Early lift fades to zero over time |
| Recommendation | A clear ship / don't-ship decision |

## Key findings
*(Fill in after running the notebook.)*
- 7-day retention: gate_30 = __%, gate_40 = __% (p = __)
- Recommendation: __
- Peeking daily produced a __% false positive rate vs. __% for a fixed-length test.

## Project structure
```
├── data/            # put cookie_cats.csv here (see data/README.md)
├── notebooks/       # cookie_cats_ab_test.ipynb – the main analysis
├── src/ab_utils.py  # reusable test, bootstrap, power and simulation functions
├── reports/figures/ # charts saved by the notebook
└── requirements.txt
```

## How to run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Download the dataset into `data/` (link in `data/README.md`), open `notebooks/cookie_cats_ab_test.ipynb` in VS Code, select the `.venv` kernel, and click **Run All**.

## Tools
Python · pandas · SciPy · statsmodels · matplotlib · Jupyter
