# Machine Learning for US Treasury Yield Estimation: Accuracy, Uncertainty, and Mispricing

When some US Treasury bonds are hidden, can a Gaussian process predict their yields better than the standard
Nelson–Siegel–Svensson curve, and can its own uncertainty be trusted? This project compares eight models
on 45 trading days from calm, rate-hiking and stress periods (2017–2023), checks the results against market states found
by clustering, and tests whether the gaps between actual and predicted yields close the next day.

Semester project, Advanced Data Analytics, HEC Lausanne, autumn 2026. Author: Claudio Marcoli.

- **Paper:** [paper.pdf](paper.pdf)
- **Recording:** [video presentation, about 14 minutes](https://drive.google.com/file/d/1rrY3QD1BOTGreHm5gzLeLW512Xa0_1in/view?usp=share_link)

## Installation

Python 3.14 is required (https://www.python.org/downloads/).

```bash
python3.14 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run every command from the repository root, in this order:

```bash
python code/01_data.py           # checks the raw data (downloads it only if a file is missing)
```

Then run the notebooks `code/02_cleaning.ipynb` to `code/10_robustness.ipynb` in order, each from top to bottom
("Run All" in VS Code or Jupyter). Each notebook reads what the previous ones saved. To run them all from a terminal:

```bash
for n in code/0[2-9]*.ipynb code/10*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$n"; done
```

The tests of the bond calculations and the models:

```bash
python -m pytest tests
```

| Step | What it does | Main output | Time |
|---|---|---|---|
| `01_data.py` | Checks the sample of dates and the three raw datasets | `results/data/` | seconds |
| `02_cleaning` | Cleans the prices, adds bond age, computes yields | `data/processed/bond_panel.csv` | 15 s |
| `03_eda` | Describes the data | figures and tables | seconds |
| `04_features` | Model inputs and the five groups of hidden bonds | `data/processed/model_features.csv` | seconds |
| `05_tuning` | Chooses each model's settings (nested cross-validation) | `results/regression/selected_parameters.csv` | seconds, or 40 min (see below) |
| `06_prediction` | Predicts every hidden bond with every model | `results/regression/predictions.csv` | 2–4 min |
| `07_evaluation` | Ranks the models, tests the differences, checks the GP intervals | figures and tables | seconds |
| `08_regimes` | Finds market states since 1990 (PCA and Gaussian mixture) | `results/regimes/market_states.csv` | 1 min |
| `09_mispricing` | Do the gaps close the next day, and does it pay to trade them? | figures and tables | 1 min |
| `10_robustness` | Few visible bonds, hidden sections of the curve, wider settings | figures and tables | 3–6 min |

All figures of the paper are saved in `figures/` (PDF) and all tables in `tables/` (LaTeX).

**Running time and computer.** The whole project runs in about 12 minutes. It was developed and run on a MacBook Air
(Apple silicon) in VS Code, and tested again from a clean copy on a Linux machine with 2 cores. No other resources are
needed.

**The 40-minute search.** Notebook 05 reuses the saved choices in `results/regression/selected_parameters.csv`. To
redo the full search (196,020 model fits), set `RUN_SEARCH = True` at the top of section 2 of notebook 05. It takes
about 40 minutes on the MacBook Air.

**Repeating the results on another computer.** Computers can differ in the last decimal places of the computed yields.
This does not change the results of the parametric curves or the Gaussian processes, but when two settings of a tree
model are almost equally good, another computer can pick the other one, so the tree models' errors can differ slightly
(in the second decimal of a basis point).

## Repository layout

```
code/           01_data.py and notebooks 02–10, one stage each
code/utils/     functions used by the notebooks (bond maths, models, validation, evaluation, ...)
code/config.py  paths, dates and the random seed (2026)
tests/          tests of the bond maths and the models
data/raw/       the original data, unchanged
data/design/    the sampled dates
data/processed/ the cleaned data (created by notebooks 02 and 04)
results/        saved results used by later notebooks
figures/        figures of the paper
tables/         tables of the paper
paper.pdf       the paper
```

## Data

All three datasets are published by the US Department of the Treasury. They are works of the US federal government,
which are not protected by copyright in the United States (17 U.S.C. § 105), so they can be included in this
repository.

1. **FedInvest historical prices** (Bureau of the Fiscal Service), `data/raw/fedinvest/`: end-of-day, buy and sell
   prices of every marketable Treasury security, one file per day, for 81 days. They were downloaded by hand from
   https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate (choose the date, then download the CSV) and
   saved as `fedinvest_YYYY-MM-DD.csv`.
2. **Treasury auction history** (Fiscal Data), `data/raw/treasury_auctions.csv`: every auction since 1987, with issue
   and maturity dates. Downloaded by `01_data.py` from the Fiscal Data API,
   https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/.
3. **Daily Treasury par yield curve rates**, `data/raw/treasury_yields.csv` (original XML files in
   `data/raw/treasury_xml/`): the official yield curve from 1990 to 10 November 2026. Downloaded by `01_data.py` from
   https://home.treasury.gov/treasury-daily-interest-rate-xml-feed.

**Sample of dates.** 15 days were drawn at random (seed 2026) from each period: calm (January 2017 – July 2019), hiking
(March – October 2022) and stress (9 March – 9 April 2020 and 9–31 March 2023). Each day is paired with the next trading
day, which gives 81 different days. The draw is in `data/design/sample_dates.csv` and is checked by `code/sample_dates.py`.

## Tools and code by others

OpenAI ChatGPT and Claude (Anthropic) helped write, revise, and check the project’s code and documentation. The code and notebooks identify AI assistance where used, and the paper’s appendix describes each tool’s role in more detail. The author chose the research question, made the final design and modelling decisions, and takes responsibility for the code and results.
